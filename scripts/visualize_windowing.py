
"""Scientific visualizations for D4 EEG windowing and duration truncation."""

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import yaml

from src.data.loader import CHANNELS, load_signal
from src.preprocess.pipeline import preprocess
from src.preprocess.windowing import (
    truncate_signal,
    sliding_windows,
)


# ==================================================
# 1. Project settings
# ==================================================

ROOT = Path(__file__).resolve().parents[1]

CONFIG_PATH = ROOT / "configs" / "default.yaml"

RAW_FS = 200

EXPERIMENT_LABELS = {
    1: "Rest open",
    2: "Rest closed",
    5: "Native\nIn-ear",
    6: "Non-native\nIn-ear",
    7: "Neutral\nIn-ear",
    8: "Native\nBone",
    9: "Non-native\nBone",
    10: "Neutral\nBone",
}


# ==================================================
# 2. Configuration and dataset loading
# ==================================================


def load_config():
    """Load the project YAML configuration."""

    with CONFIG_PATH.open() as file:
        return yaml.safe_load(file)


def load_preprocessed_recording(recording, config):
    """Load and preprocess one EEG recording."""

    raw_dir = ROOT / config["paths"]["raw"]

    parquet_path = (
        raw_dir.parent
        / "parquet"
        / "Segmented_Data"
        / f"{recording}.parquet"
    )

    csv_path = (
        raw_dir
        / "Segmented_Data"
        / f"{recording}.csv"
    )

    if parquet_path.is_file():
        path = parquet_path

    elif csv_path.is_file():
        path = csv_path

    else:
        raise FileNotFoundError(
            f"Recording not found: {recording}"
        )

    signal = load_signal(path)

    cleaned, fs = preprocess(
        signal,
        RAW_FS,
        config
    )

    return cleaned, fs


def save_figure(fig, output_dir, filename):
    """Save a figure at publication-quality resolution."""

    output_dir.mkdir(
        parents=True,
        exist_ok=True
    )

    path = output_dir / filename

    fig.savefig(
        path,
        dpi=300,
        bbox_inches="tight",
        facecolor="white"
    )

    print("Saved:", path)


# ==================================================
# 3. Duration truncation visualization
# ==================================================


def plot_duration_cap(
    signal,
    fs,
    recording,
    config,
    output_dir
):
    """Show retained and discarded portions of a recording."""

    cap = config["preprocess"]["max_duration_s"]

    truncated = truncate_signal(
        signal,
        fs,
        cap
    )

    original_duration = signal.shape[1] / fs

    retained_duration = truncated.shape[1] / fs

    time = np.arange(signal.shape[1]) / fs

    fig, axes = plt.subplots(
        4,
        1,
        figsize=(14, 9),
        sharex=True
    )

    for channel, ax in enumerate(axes):

        ax.plot(
            time,
            signal[channel],
            color="steelblue",
            linewidth=0.5
        )

        ax.axvspan(
            0,
            retained_duration,
            color="seagreen",
            alpha=0.08,
            label="Retained duration"
        )

        if original_duration > retained_duration:

            ax.axvspan(
                retained_duration,
                original_duration,
                color="darkorange",
                alpha=0.18,
                label="Discarded duration"
            )

            ax.axvline(
                retained_duration,
                color="darkred",
                linestyle="--",
                linewidth=1.2
            )

        ax.set_ylabel(
            f"{CHANNELS[channel]} (µV)"
        )

        ax.grid(alpha=0.2)

    axes[0].legend(loc="upper right")

    axes[-1].set_xlabel("Time (seconds)")

    axes[-1].set_xlim(
        0,
        original_duration
    )

    fig.suptitle(
        f"{recording}: Duration truncation\n"
        f"{original_duration:.3f} s → "
        f"{retained_duration:.3f} s",
        fontsize=15,
        fontweight="bold"
    )

    fig.tight_layout()

    save_figure(
        fig,
        output_dir,
        f"{recording}_duration_cap.png"
    )


# ==================================================
# 4. Sliding-window visualization
# ==================================================


def plot_sliding_windows(
    signal,
    fs,
    recording,
    config,
    output_dir
):
    """Show the first four windows on a real EEG channel."""

    length_s = config["window"]["length_s"]

    overlap = config["window"]["overlap"]

    window_size = int(round(length_s * fs))

    hop_size = int(round(
        window_size * (1 - overlap)
    ))

    window_duration = window_size / fs

    hop_duration = hop_size / fs

    windows = sliding_windows(
        signal,
        fs,
        length_s,
        overlap
    )

    n_display = min(4, len(windows))

    if n_display == 0:
        raise ValueError(
            "Recording contains no complete windows."
        )

    display_samples = (
        (n_display - 1) * hop_size
        + window_size
    )

    display_duration = display_samples / fs

    time = np.arange(display_samples) / fs

    colors = [
        "steelblue",
        "seagreen",
        "darkorange",
        "mediumpurple"
    ]

    fig, axes = plt.subplots(
        2,
        1,
        figsize=(13, 7),
        sharex=True,
        gridspec_kw={
            "height_ratios": [2, 1]
        }
    )

    axes[0].plot(
        time,
        signal[0, :display_samples],
        color="black",
        linewidth=0.9
    )

    for index in range(n_display):

        start = index * hop_duration

        end = start + window_duration

        color = colors[index]

        axes[0].axvline(
            start,
            color=color,
            linestyle="--",
            alpha=0.8
        )

        axes[0].axvspan(
            start,
            end,
            color=color,
            alpha=0.10
        )

        axes[1].barh(
            index,
            window_duration,
            left=start,
            height=0.65,
            color=color,
            alpha=0.75
        )

        axes[1].text(
            start + window_duration / 2,
            index,
            f"Window {index}",
            ha="center",
            va="center",
            color="white",
            fontweight="bold"
        )

    axes[0].set_ylabel(
        f"{CHANNELS[0]} (µV)"
    )

    axes[0].set_title(
        "Preprocessed EEG signal"
    )

    axes[1].set_yticks(
        range(n_display)
    )

    axes[1].set_yticklabels([
        f"W{index}"
        for index in range(n_display)
    ])

    axes[1].invert_yaxis()

    axes[1].set_xlabel("Time (seconds)")

    axes[1].set_xlim(
        0,
        display_duration
    )

    axes[0].grid(alpha=0.2)

    axes[1].grid(
        axis="x",
        alpha=0.2
    )

    fig.suptitle(
        f"{recording}: Sliding-window segmentation\n"
        f"{length_s:g} s windows | "
        f"{overlap * 100:g}% overlap | "
        f"{hop_duration:g} s stride",
        fontsize=15,
        fontweight="bold"
    )

    fig.tight_layout()

    save_figure(
        fig,
        output_dir,
        f"{recording}_sliding_windows.png"
    )


# ==================================================
# 5. Individual window visualization
# ==================================================


def plot_individual_window(
    signal,
    fs,
    recording,
    config,
    output_dir,
    window_index=0
):
    """Plot all four channels within one EEG window."""

    length_s = config["window"]["length_s"]

    overlap = config["window"]["overlap"]

    windows = sliding_windows(
        signal,
        fs,
        length_s,
        overlap
    )

    if not 0 <= window_index < len(windows):
        raise ValueError(
            f"Invalid window index: {window_index}"
        )

    window = windows[window_index]

    window_size = window.shape[1]

    hop_size = int(round(
        window_size * (1 - overlap)
    ))

    start_time = window_index * hop_size / fs

    end_time = start_time + window_size / fs

    time = np.arange(window_size) / fs

    fig, axes = plt.subplots(
        4,
        1,
        figsize=(12, 8),
        sharex=True
    )

    for channel, ax in enumerate(axes):

        ax.plot(
            time,
            window[channel],
            color="steelblue",
            linewidth=0.9
        )

        ax.set_ylabel(
            f"{CHANNELS[channel]} (µV)"
        )

        ax.grid(alpha=0.25)

    axes[-1].set_xlabel(
        "Time within window (seconds)"
    )

    axes[-1].set_xlim(
        0,
        window_size / fs
    )

    fig.suptitle(
        f"{recording}: EEG window {window_index}\n"
        f"Recording interval: "
        f"{start_time:g}–{end_time:g} s | "
        f"Shape: {window.shape}",
        fontsize=15,
        fontweight="bold"
    )

    fig.tight_layout()

    save_figure(
        fig,
        output_dir,
        f"{recording}_window_{window_index:02d}.png"
    )


# ==================================================
# 6. Window-count distribution
# ==================================================


def plot_window_distribution(
    table,
    output_dir
):
    """Show the number of windows per recording."""

    distribution = (
        table["actual_windows"]
        .value_counts()
        .sort_index()
    )

    fig, ax = plt.subplots(
        figsize=(9, 6)
    )

    bars = ax.bar(
        distribution.index.astype(str),
        distribution.values,
        color="steelblue",
        edgecolor="black",
        linewidth=0.6
    )

    ax.bar_label(
        bars,
        padding=4
    )

    ax.set_xlabel(
        "Complete windows per recording"
    )

    ax.set_ylabel(
        "Number of recordings"
    )

    ax.set_title(
        "EEG window-count distribution",
        fontweight="bold",
        fontsize=15
    )

    ax.set_ylim(
        0,
        distribution.max() * 1.12
    )

    ax.grid(
        axis="y",
        alpha=0.2
    )

    fig.tight_layout()

    save_figure(
        fig,
        output_dir,
        "window_count_distribution.png"
    )


# ==================================================
# 7. Windows per experiment
# ==================================================


def plot_windows_by_experiment(
    table,
    output_dir
):
    """Show the total available windows per experiment."""

    counts = (
        table.groupby("experiment")["actual_windows"]
        .sum()
        .sort_index()
    )

    labels = [
        f"EX{experiment:02d}\n"
        f"{EXPERIMENT_LABELS.get(experiment, '')}"
        for experiment in counts.index
    ]

    colors = [
        "gray" if experiment in [1, 2]
        else "steelblue" if experiment in [5, 6, 7]
        else "seagreen"
        for experiment in counts.index
    ]

    fig, ax = plt.subplots(
        figsize=(13, 6)
    )

    bars = ax.bar(
        labels,
        counts.values,
        color=colors,
        edgecolor="black",
        linewidth=0.5
    )

    ax.bar_label(
        bars,
        padding=4,
        fmt="%.0f"
    )

    ax.set_ylabel("Complete EEG windows")

    ax.set_title(
        f"EEG windows per experiment "
        f"(total = {int(counts.sum()):,})",
        fontsize=15,
        fontweight="bold"
    )

    ax.set_ylim(
        0,
        counts.max() * 1.15
    )

    ax.grid(
        axis="y",
        alpha=0.2
    )

    fig.tight_layout()

    save_figure(
        fig,
        output_dir,
        "windows_by_experiment.png"
    )


# ==================================================
# 8. Main execution
# ==================================================


def main():

    parser = argparse.ArgumentParser(
        description="Generate D4 EEG windowing figures."
    )

    parser.add_argument(
        "--recording",
        default="s01_ex05",
        help="Recording used for window visualization."
    )

    parser.add_argument(
        "--cap-recording",
        default="s03_ex07",
        help="Recording used for duration-cap visualization."
    )

    parser.add_argument(
        "--window-index",
        type=int,
        default=0,
        help="Window index to visualize."
    )

    parser.add_argument(
        "--no-show",
        action="store_true",
        help="Save figures without opening plot windows."
    )

    args = parser.parse_args()

    if args.no_show:
        plt.switch_backend("Agg")

    config = load_config()

    results_dir = ROOT / config["paths"]["results"]

    output_dir = (
        results_dir
        / "figures"
        / "windowing"
    )

    diagnostics_path = (
        results_dir
        / "diagnostics"
        / "windowing_validation.csv"
    )

    if not diagnostics_path.is_file():
        raise FileNotFoundError(
            "Run python -m scripts.validate_windowing first."
        )

    table = pd.read_csv(diagnostics_path)

    if len(table) != 240 or not table["status"].eq("PASS").all():
        raise ValueError(
            "Windowing diagnostics are incomplete "
            "or contain failed recordings."
        )

    # Figure 1: long recording before duration cap.

    cap_signal, cap_fs = load_preprocessed_recording(
        args.cap_recording,
        config
    )

    plot_duration_cap(
        cap_signal,
        cap_fs,
        args.cap_recording,
        config,
        output_dir
    )

    # Figures 2 and 3: windowing on retained EEG.

    signal, fs = load_preprocessed_recording(
        args.recording,
        config
    )

    signal = truncate_signal(
        signal,
        fs,
        config["preprocess"]["max_duration_s"]
    )

    plot_sliding_windows(
        signal,
        fs,
        args.recording,
        config,
        output_dir
    )

    plot_individual_window(
        signal,
        fs,
        args.recording,
        config,
        output_dir,
        args.window_index
    )

    # Figures 4 and 5: full dataset statistics.

    plot_window_distribution(
        table,
        output_dir
    )

    plot_windows_by_experiment(
        table,
        output_dir
    )

    print("\nD4 visualization completed successfully.")

    print("Output directory:", output_dir)

    if args.no_show:
        plt.close("all")
    else:
        plt.show()


if __name__ == "__main__":
    main()
