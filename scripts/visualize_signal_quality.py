
"""D5: Visualize dataset-wide EEG signal quality."""

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import yaml

from src.data.loader import CHANNELS


ROOT = Path(__file__).resolve().parents[1]
CONFIG_PATH = ROOT / "configs" / "default.yaml"


def save_figure(fig, output_dir, filename, show=False):
    """Save a reproducible scientific figure."""

    path = output_dir / filename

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


def plot_recording_durations(table, output_dir, show=False):
    """Display the recording duration distribution."""

    recordings = table.drop_duplicates("recording")

    durations = recordings["raw_duration_s"]

    fig, ax = plt.subplots(figsize=(11, 6))

    ax.hist(
        durations,
        bins=30,
        color="steelblue",
        edgecolor="white",
    )

    ax.axvline(
        120,
        color="tab:red",
        linestyle="--",
        label="Nominal duration: 120 s",
    )

    ax.set_yscale("log")

    ax.set_xlabel("Recording duration (s)")
    ax.set_ylabel("Recording count (log scale)")
    ax.set_title("D5 — Recording duration distribution")

    ax.legend()
    ax.grid(axis="y", alpha=0.2)

    fig.tight_layout()

    save_figure(
        fig,
        output_dir,
        "recording_duration_distribution.png",
        show,
    )


def plot_channel_sd(table, output_dir, show=False):
    """Compare channel SD distributions before and after cleaning."""

    fig, axes = plt.subplots(
        1,
        2,
        figsize=(13, 6),
        sharey=True,
    )

    all_positive = (
        table[["raw_std", "cleaned_std"]] > 0
    ).all().all()

    for ax, stage, title in zip(
        axes,
        ("raw", "cleaned"),
        ("Original segmented EEG", "Our preprocessed EEG"),
    ):

        values = [
            table.loc[
                table["channel"] == channel,
                f"{stage}_std",
            ].to_numpy()
            for channel in CHANNELS
        ]

        ax.boxplot(
            values,
            tick_labels=CHANNELS,
            showfliers=True,
            patch_artist=True,
            boxprops={
                "facecolor": "lightsteelblue",
            },
            medianprops={
                "color": "tab:blue",
                "linewidth": 2,
            },
        )

        if all_positive:
            ax.set_yscale("log")

        ax.set_title(title)
        ax.set_xlabel("EEG channel")
        ax.set_ylabel("Standard deviation (µV)")

        ax.grid(axis="y", alpha=0.2)

    fig.suptitle(
        "D5 — Channel amplitude variability",
        fontsize=15,
    )

    fig.tight_layout()

    save_figure(
        fig,
        output_dir,
        "channel_sd_distribution.png",
        show,
    )


def plot_cleaned_sd_heatmap(
    table,
    output_dir,
    show=False,
):
    """Visualize cleaned SD for all recordings and channels."""

    matrix = table.pivot(
        index="recording",
        columns="channel",
        values="cleaned_std",
    )

    matrix = matrix.reindex(columns=CHANNELS)

    values = matrix.to_numpy()

    transformed = np.log10(1 + values)

    fig, ax = plt.subplots(figsize=(8, 16))

    image = ax.imshow(
        transformed,
        aspect="auto",
        interpolation="nearest",
        cmap="viridis",
    )

    ax.set_xticks(np.arange(len(CHANNELS)))
    ax.set_xticklabels(CHANNELS)

    positions = np.arange(0, len(matrix), 12)

    ax.set_yticks(positions)

    ax.set_yticklabels(
        matrix.index[positions],
        fontsize=8,
    )

    ax.set_xlabel("EEG channel")
    ax.set_ylabel("Recording")

    ax.set_title(
        "D5 — Preprocessed EEG variability\n"
        "240 recordings × 4 channels"
    )

    colorbar = fig.colorbar(image, ax=ax)

    colorbar.set_label("log10(1 + SD in µV)")

    fig.tight_layout()

    save_figure(
        fig,
        output_dir,
        "cleaned_sd_heatmap.png",
        show,
    )


def plot_outlier_counts(table, output_dir, show=False):
    """Summarize exploratory SD flags per EEG channel."""

    columns = [
        "raw_low_sd",
        "raw_high_sd",
        "cleaned_low_sd",
        "cleaned_high_sd",
    ]

    labels = [
        "Raw low SD",
        "Raw high SD",
        "Cleaned low SD",
        "Cleaned high SD",
    ]

    counts = (
        table.groupby("channel")[columns]
        .sum()
        .reindex(CHANNELS)
    )

    fig, ax = plt.subplots(figsize=(12, 6))

    x = np.arange(len(CHANNELS))
    width = 0.18

    colors = [
        "lightskyblue",
        "steelblue",
        "navajowhite",
        "darkorange",
    ]

    for index, (column, label, color) in enumerate(
        zip(columns, labels, colors)
    ):

        bars = ax.bar(
            x + (index - 1.5) * width,
            counts[column],
            width,
            label=label,
            color=color,
        )

        ax.bar_label(
            bars,
            padding=3,
            fontsize=9,
        )

    ax.set_xticks(x)
    ax.set_xticklabels(CHANNELS)

    ax.set_ylabel("Number of flagged recordings")

    ax.set_title(
        "D5 — Exploratory channel SD outlier flags"
    )

    ax.legend()
    ax.grid(axis="y", alpha=0.2)
    ax.margins(y=0.15)

    fig.tight_layout()

    save_figure(
        fig,
        output_dir,
        "sd_outlier_counts.png",
        show,
    )


def plot_band_power_differences(
    comparison,
    output_dir,
    show=False,
):
    """Compare integrated spectral power with authors' filtering."""

    bands = [
        "delta",
        "theta",
        "alpha",
        "beta",
        "gamma",
        "common_passband",
        "upper_passband",
        "mains_region",
    ]

    values = []

    for band in bands:

        band_values = comparison.loc[
            comparison["band"] == band,
            "cleaned_vs_authors_db",
        ].dropna().to_numpy()

        if band_values.size == 0:
            band_values = np.array([np.nan])

        values.append(band_values)

    fig, ax = plt.subplots(figsize=(13, 6))

    ax.boxplot(
        values,
        tick_labels=[
            "Delta",
            "Theta",
            "Alpha",
            "Beta",
            "Gamma",
            "1–40 Hz",
            "40–45 Hz",
            "49–51 Hz",
        ],
        patch_artist=True,
        boxprops={
            "facecolor": "lightsteelblue",
        },
        medianprops={
            "color": "tab:blue",
            "linewidth": 2,
        },
    )

    ax.axhline(
        0,
        color="tab:red",
        linestyle="--",
        label="Equal spectral power",
    )

    ax.set_ylabel("Our power / authors' power (dB)")
    ax.set_xlabel("Frequency band")

    ax.set_title(
        "D5 — Spectral power differences relative to Filtered_Data"
    )

    ax.legend()
    ax.grid(axis="y", alpha=0.2)

    fig.tight_layout()

    save_figure(
        fig,
        output_dir,
        "filtered_band_power_difference.png",
        show,
    )


def main():

    parser = argparse.ArgumentParser(
        description="Generate D5 signal quality figures."
    )

    parser.add_argument(
        "--show",
        action="store_true",
        help="Display figures interactively.",
    )

    args = parser.parse_args()

    if not args.show:
        plt.switch_backend("Agg")

    with CONFIG_PATH.open() as file:
        config = yaml.safe_load(file)

    results_dir = ROOT / config["paths"]["results"]

    diagnostics_dir = results_dir / "diagnostics"

    output_dir = results_dir / "figures" / "quality"

    quality_path = (
        diagnostics_dir / "signal_quality_channels.csv"
    )

    comparison_path = (
        diagnostics_dir / "filtered_data_comparison.csv"
    )

    if not quality_path.is_file():
        raise FileNotFoundError(
            "Run scripts.assess_signal_quality first."
        )

    if not comparison_path.is_file():
        raise FileNotFoundError(
            "Run scripts.compare_filtered_data first."
        )

    table = pd.read_csv(quality_path)

    comparison = pd.read_csv(comparison_path)

    if len(table) != 960:
        raise ValueError("Expected 960 quality-assessment rows.")

    if table["recording"].nunique() != 240:
        raise ValueError("Expected 240 recordings.")

    if comparison["recording"].nunique() < 6:
        raise ValueError(
            "D5 requires at least six matched recordings."
        )

    output_dir.mkdir(parents=True, exist_ok=True)

    plot_recording_durations(
        table, output_dir, args.show
    )

    plot_channel_sd(
        table, output_dir, args.show
    )

    plot_cleaned_sd_heatmap(
        table, output_dir, args.show
    )

    plot_outlier_counts(
        table, output_dir, args.show
    )

    plot_band_power_differences(
        comparison, output_dir, args.show
    )

    print()
    print("D5 quality visualization completed successfully.")


if __name__ == "__main__":
    main()
