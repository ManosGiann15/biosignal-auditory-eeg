from copy import deepcopy
from pathlib import Path
from time import perf_counter

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import yaml

from src.data.loader import (list_recordings, load_signal)

from src.preprocess.pipeline import preprocess

from src.preprocess.emd import (decompose_channel, reconstruct_channel)

from scripts.validate_emd_synthetic import (power_spectrum, dominant_frequency, rms)


# ============================================================
# CONFIGURATION
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parents[1]

DIAGNOSTICS_DIR = (PROJECT_ROOT / "results" / "diagnostics")

OUTPUT_DIR = (PROJECT_ROOT / "results" / "figures" / "emd")

CONFIG_PATH = (PROJECT_ROOT / "configs" / "default.yaml")

CHANNELS = ["T7", "F8", "Cz", "P4"]

BANDS = ["delta", "theta", "alpha", "beta", "gamma"]

EXPERIMENTS = [
    "A_frequency_separation",
    "B_muscle_like_interference",
    "C_transient_disturbance",
    "D_legitimate_beta_gamma",
    "E_boundary_effects",
]

EXPERIMENT_LABELS = [
    "A\nFrequency",
    "B\nContinuous",
    "C\nTransient",
    "D\nClean signal",
    "E\nBoundary",
]

BASELINE_COLOR = "#64748b"
EMD_COLOR = "#0f766e"
REMOVED_COLOR = "#b91c1c"
SECONDARY_COLOR = "#2563eb"
WARNING_COLOR = "#d97706"

DPI = 200

ATOL = 1e-10
RTOL = 1e-10

DROP_IMFS = [0]

CASE_STUDIES = [
    (1, 5, 0, "F8", "Highest removed RMS"),
    (1, 8, 0, "P4", "Lowest first-IMF dominant frequency"),
    (1, 8, 0, "F8", "Increased standard deviation after EMD"),
    (6, 1, 1, "T7", "Lowest waveform correlation"),
    (4, 10, 0, "T7", "Second-lowest waveform correlation"),
    (13, 9, 0, "F8", "Substantial waveform modification"),
]

SYNTHETIC_FOOTNOTE = (
    "Controlled synthetic experiments; "
    "not physiological EEG results."
)

REAL_FOOTNOTE = (
    "Real EEG: D3 baseline versus first-IMF removal. "
    "Signal modification does not establish artifact removal."
)


# ============================================================
# 1. FIGURE UTILITIES
# ============================================================


def configure_style():
    """Configure consistent scientific plot formatting."""
    plt.rcParams.update({
        "font.family": "DejaVu Sans",
        "font.size": 10,
        "axes.titlesize": 12,
        "axes.labelsize": 10,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.grid": True,
        "grid.alpha": 0.18,
        "grid.linestyle": "--",
        "legend.frameon": False,
        "figure.facecolor": "white",
        "axes.facecolor": "white",
        "savefig.facecolor": "white",
        "figure.titlesize": 15,
    })


def save_figure(fig, filename, footnote):
    """Save a figure with a consistent methodological footnote."""
    fig.text(
        0.5,
        0.015,
        footnote,
        ha="center",
        va="bottom",
        fontsize=8,
        color="#475569",
        wrap=True,
    )

    fig.tight_layout(rect=(0, 0.045, 1, 0.94))

    path = OUTPUT_DIR / filename

    fig.savefig(path, dpi=DPI, bbox_inches="tight", pad_inches=0.15)

    plt.close(fig)

    print(f"Created: {path.relative_to(PROJECT_ROOT)}", flush=True)


def finite_values(values):
    """Return finite numerical values for plotting."""
    values = np.asarray(values, dtype=np.float64)

    return values[np.isfinite(values)]


def annotate_bars(ax, bars, decimals=2):
    """Add numerical labels above or below bars."""
    for bar in bars:

        height = bar.get_height()

        if not np.isfinite(height):
            continue

        offset = 4 if height >= 0 else -4

        ax.annotate(
            f"{height:.{decimals}f}",
            xy=(bar.get_x() + bar.get_width() / 2, height),
            xytext=(0, offset),
            textcoords="offset points",
            ha="center",
            va=("bottom" if height >= 0 else "top"),
            fontsize=8,
        )


def draw_heatmap(
    ax,
    values,
    title,
    colorbar_label,
    decimals=2,
    cmap="viridis",
    vmin=None,
    vmax=None,
):
    """Draw an annotated heatmap from a DataFrame."""
    matrix = values.to_numpy(dtype=np.float64)
    image = ax.imshow(matrix, aspect="auto", cmap=cmap, vmin=vmin, vmax=vmax)

    ax.set_xticks(
        np.arange(len(values.columns)),
        labels=[str(column).capitalize() for column in values.columns],
    )

    ax.set_yticks(np.arange(len(values.index)), labels=values.index)

    ax.set_title(title)

    ax.grid(False)

    for row in range(matrix.shape[0]):

        for column in range(matrix.shape[1]):

            value = matrix[row, column]

            if not np.isfinite(value):
                label = "N/A"
                text_color = "black"

            else:
                label = f"{value:.{decimals}f}"
                rgba = image.cmap(image.norm(value))
                luminance = (0.2126 * rgba[0] + 0.7152 * rgba[1] + 0.0722 * rgba[2])
                text_color = ("black" if luminance > 0.5 else "white")

            ax.text(
                column,
                row,
                label,
                ha="center",
                va="center",
                fontsize=9,
                color=text_color,
            )

    colorbar = ax.figure.colorbar(image, ax=ax, fraction=0.046, pad=0.04)

    colorbar.set_label(colorbar_label)


# ============================================================
# 2. LOAD AND VALIDATE DIAGNOSTIC TABLES
# ============================================================


def load_diagnostics():
    """Load all eight principal D7 diagnostic tables."""
    filenames = {
        "synthetic_summary":
            "emd_synthetic_summary.csv",

        "synthetic_imfs":
            "emd_synthetic_imfs.csv",

        "synthetic_bands":
            "emd_synthetic_band_power.csv",

        "real_channels":
            "emd_real_channels.csv",

        "real_recordings":
            "emd_real_recordings.csv",

        "real_imfs":
            "emd_real_imfs.csv",

        "real_bands":
            "emd_real_band_power.csv",

        "real_summary":
            "emd_real_summary.csv",
    }
    tables = {}

    for name, filename in filenames.items():

        path = DIAGNOSTICS_DIR / filename

        if not path.is_file():

            raise FileNotFoundError(f"Missing diagnostic file: {path}")

        tables[name] = pd.read_csv(path)

        print(f"{filename}: " f"{tables[name].shape}")

    return tables


def validate_diagnostics(tables):
    """Reject incomplete or inconsistent validation results."""
    synthetic = tables["synthetic_summary"]
    synthetic_imfs = tables["synthetic_imfs"]
    synthetic_bands = tables["synthetic_bands"]
    channels = tables["real_channels"]
    recordings = tables["real_recordings"]
    imfs = tables["real_imfs"]
    bands = tables["real_bands"]
    summary = tables["real_summary"]

    assert len(synthetic) == 5

    assert set(synthetic["experiment"]) == set(EXPERIMENTS)

    assert len(synthetic_bands) == 25

    assert (synthetic["software_validation"] == "PASS").all()

    assert (synthetic_imfs["component_type"] == "residue").sum() == 5

    assert len(channels) == 960

    assert len(recordings) == 240

    assert len(bands) == 4800

    assert len(summary) == 1

    assert recordings["subject"].nunique() == 20

    assert channels["samples"].sum() == 23_162_396

    assert summary.loc[0, "validation_scope"] == "full_dataset"

    assert summary.loc[0, "validation_status"] == "PASS"

    assert (channels["software_validation"] == "PASS").all()

    assert (recordings["software_validation"] == "PASS").all()

    assert (imfs["component_type"] == "residue").sum() == len(channels)

    assert (imfs["component_type"] == "IMF").sum() == channels["n_imfs"].sum()

    assert not imfs.loc[imfs["component_type"] == "residue", "removed"].any()

    keys = ["subject", "experiment", "session", "channel"]

    assert not channels.duplicated(keys).any()

    assert not bands.duplicated(keys + ["band"]).any()

    assert not recordings.duplicated(keys[:3]).any()

    assert set(channels["channel"]) == set(CHANNELS)

    assert set(bands["band"]) == set(BANDS)

    assert channels["first_imf_available"].all()

    np.testing.assert_allclose(
        recordings["emd_processing_time_s"].sum(),
        channels["emd_processing_time_s"].sum(),
        atol=ATOL,
        rtol=RTOL,
    )

    print("\nDiagnostic integrity checks: PASS")


# ============================================================
# 3. FIGURE 01 — SYNTHETIC EXPERIMENTAL OUTCOMES
# ============================================================


def plot_synthetic_outcomes(tables):
    """Compare reference recovery across five experiments."""
    data = (tables["synthetic_summary"] .set_index("experiment") .loc[EXPERIMENTS])
    x = np.arange(len(EXPERIMENTS))
    width = 0.36
    fig, axes = plt.subplots(1, 3, figsize=(16, 5.8))

    fig.suptitle("D7 — Controlled synthetic EMD outcomes", fontweight="bold")

    # Panel A: Reference RMSE.
    ax = axes[0]
    before = data["before_rmse"].to_numpy()
    after = data["after_rmse"].to_numpy()
    after_colors = [
        EMD_COLOR if a < b else REMOVED_COLOR
        for b, a in zip(before, after)
    ]
    bars_before = ax.bar(
        x - width / 2,
        before,
        width,
        color=BASELINE_COLOR,
        label="D3 baseline",
    )
    bars_after = ax.bar(
        x + width / 2,
        after,
        width,
        color=after_colors,
        label="D3 + EMD",
    )

    annotate_bars(ax, bars_before)
    annotate_bars(ax, bars_after)

    ax.set_xticks(x, EXPERIMENT_LABELS)

    ax.set_ylabel("Reference RMSE (µV)")

    ax.set_title("A. Reference reconstruction error")

    ax.set_ylim(0, max(before.max(), after.max()) * 1.25)

    ax.legend(loc="upper left")

    # Panel B: SNR improvement.
    ax = axes[1]
    improvement = data["snr_improvement_db"].to_numpy()
    valid = np.isfinite(improvement)
    colors = [
        EMD_COLOR if value >= 0 else REMOVED_COLOR
        for value in improvement[valid]
    ]
    bars = ax.bar(x[valid], improvement[valid], color=colors, width=0.65)

    annotate_bars(ax, bars)

    for index in x[~valid]:

        ax.text(index, 1.0, "N/A", ha="center", fontsize=9)

    ax.axhline(0, color="black", linewidth=0.8)

    ax.set_xticks(x, EXPERIMENT_LABELS)

    ax.set_ylabel("SNR change (dB)")

    ax.set_title("B. Reference SNR improvement")

    ax.margins(y=0.20)

    # Panel C: Reference correlation.
    ax = axes[2]

    ax.bar(
        x - width / 2,
        data["before_reference_correlation"],
        width,
        color=BASELINE_COLOR,
        label="D3 baseline",
    )

    ax.bar(
        x + width / 2,
        data["after_reference_correlation"],
        width,
        color=after_colors,
        label="D3 + EMD",
    )

    ax.set_xticks(x, EXPERIMENT_LABELS)

    ax.set_ylim(0, 1.08)

    ax.set_ylabel("Pearson correlation")

    ax.set_title("C. Similarity to clean reference")

    ax.legend(loc="lower left")

    save_figure(
        fig,
        "01_synthetic_outcomes.png",
        SYNTHETIC_FOOTNOTE
        + " Red indicates increased reference error. "
        + "Experiment D has undefined baseline SNR.",
    )


# ============================================================
# 4. FIGURE 02 — SYNTHETIC SPECTRAL EFFECTS
# ============================================================


def plot_synthetic_spectral_effects(tables):
    """Illustrate transient distortion and target power loss."""
    summary = (tables["synthetic_summary"] .set_index("experiment"))
    bands = tables["synthetic_bands"]
    fig, axes = plt.subplots(2, 2, figsize=(14, 10))

    fig.suptitle("D7 — Synthetic spectral effects and limitations", fontweight="bold")

    # Panel A: Band-power change heatmap.
    matrix = bands.pivot(
        index="experiment",
        columns="band",
        values="cleaned_vs_baseline_db",
    ).loc[EXPERIMENTS, BANDS]
    matrix.index = ["A", "B", "C", "D", "E"]

    draw_heatmap(
        axes[0, 0],
        matrix,
        "A. Spectral change after EMD",
        "Power change (dB)",
        decimals=1,
        cmap="RdBu_r",
        vmin=-50,
        vmax=50,
    )

    # Panel B: Legitimate signal preservation.
    ax = axes[0, 1]
    legitimate = (
        bands[bands["experiment"] == "D_legitimate_beta_gamma"]
        .set_index("band")
        .loc[BANDS]
    )
    x = np.arange(len(BANDS))

    ax.bar(
        x - 0.18,
        legitimate["baseline_power"],
        width=0.36,
        color=BASELINE_COLOR,
        label="D3 baseline",
    )

    ax.bar(
        x + 0.18,
        legitimate["cleaned_power"],
        width=0.36,
        color=EMD_COLOR,
        label="D3 + EMD",
    )

    ax.set_xticks(x, [band.capitalize() for band in BANDS])

    ax.set_ylabel("Band power (µV²)")

    ax.set_title("B. Clean signal: legitimate band power")

    ax.legend()

    # Panel C: Transient disturbance.
    ax = axes[1, 0]
    transient = summary.loc["C_transient_disturbance"]
    before = [
        transient["before_inside_burst_rmse"],
        transient["before_outside_burst_rmse"],
    ]
    after = [
        transient["after_inside_burst_rmse"],
        transient["after_outside_burst_rmse"],
    ]
    x = np.arange(2)
    bars_before = ax.bar(
        x - 0.18,
        before,
        0.36,
        color=BASELINE_COLOR,
        label="D3 baseline",
    )
    bars_after = ax.bar(
        x + 0.18,
        after,
        0.36,
        color=[EMD_COLOR, REMOVED_COLOR],
        label="D3 + EMD",
    )

    annotate_bars(ax, bars_before, 3)
    annotate_bars(ax, bars_after, 3)

    ax.set_xticks(x, ["Inside burst", "Outside burst\nand guard interval"])

    ax.set_ylabel("Reference RMSE (µV)")

    ax.set_title("C. Local improvement versus global distortion")

    ax.set_ylim(0, max(before + after) * 1.28)

    ax.legend()

    # Panel D: Boundary effects.
    ax = axes[1, 1]
    boundary = summary.loc["E_boundary_effects"]
    before = [boundary["before_edge_rmse"], boundary["before_interior_rmse"]]
    after = [boundary["after_edge_rmse"], boundary["after_interior_rmse"]]
    x = np.arange(2)
    bars_before = ax.bar(
        x - 0.18,
        before,
        0.36,
        color=BASELINE_COLOR,
        label="D3 baseline",
    )
    bars_after = ax.bar(x + 0.18, after, 0.36, color=EMD_COLOR, label="D3 + EMD")

    annotate_bars(ax, bars_before, 3)
    annotate_bars(ax, bars_after, 3)

    ax.set_xticks(x, ["Boundary\n(first/last 2 s)", "Interior"])

    ax.set_ylabel("Reference RMSE (µV)")

    ax.set_ylim(0, max(before + after) * 1.25)

    ratio = boundary["edge_to_interior_rmse_ratio"]

    ax.set_title(f"D. Boundary effects: ratio = {ratio:.2f}")

    ax.legend()

    save_figure(
        fig,
        "02_synthetic_spectral_effects.png",
        SYNTHETIC_FOOTNOTE
        + " Heatmap colors clipped at ±50 dB; "
        + "cell annotations retain actual values. "
        + "Near-zero baseline power can inflate ratios.",
    )


# ============================================================
# 5. FIGURE 03 — REAL IMF CHARACTERISTICS
# ============================================================


def plot_real_imf_characteristics(tables):
    """Summarize IMF counts and dominant frequencies."""
    channels = tables["real_channels"]
    imfs = tables["real_imfs"]
    fig, axes = plt.subplots(2, 2, figsize=(14, 10))

    fig.suptitle(
        "D7 — IMF characteristics across 960 real EEG channels",
        fontweight="bold",
    )

    # Panel A: Number of extracted IMFs.
    ax = axes[0, 0]
    counts = (channels["n_imfs"] .value_counts() .sort_index())
    bars = ax.bar(counts.index, counts.values, color=EMD_COLOR)

    annotate_bars(ax, bars, decimals=0)

    ax.set_xticks(counts.index)

    ax.set_xlabel("Number of extracted IMFs")

    ax.set_ylabel("Channel-recording combinations")

    ax.set_title("A. IMF count distribution")

    ax.set_ylim(0, counts.max() * 1.18)

    # Panel B: First-IMF dominant frequency.
    ax = axes[0, 1]
    frequencies = finite_values(channels["first_imf_dominant_frequency_hz"])

    ax.hist(
        frequencies,
        bins=np.arange(0, 52, 1),
        color=EMD_COLOR,
        alpha=0.85,
        edgecolor="white",
        linewidth=0.4,
    )

    for boundary in [4, 8, 13, 30, 45]:

        ax.axvline(boundary, color=BASELINE_COLOR, linestyle="--", linewidth=0.8)

    below_30 = (100 * np.mean(frequencies < 30))

    ax.text(
        0.03,
        0.94,
        f"Below 30 Hz: {below_30:.2f}%",
        transform=ax.transAxes,
        va="top",
        fontsize=10,
    )

    ax.set_xlim(0, 51)

    ax.set_xlabel("Dominant frequency (Hz)")

    ax.set_ylabel("Count")

    ax.set_title("B. Dominant frequency of IMF 1")

    # Panel C: Channel-specific frequency distribution.
    ax = axes[1, 0]
    values = [
        finite_values(
            channels.loc[
                channels["channel"] == channel,
                "first_imf_dominant_frequency_hz",
            ]
        )
        for channel in CHANNELS
    ]
    boxplot = ax.boxplot(
        values,
        tick_labels=CHANNELS,
        patch_artist=True,
        showfliers=True,
    )

    for box in boxplot["boxes"]:

        box.set_facecolor(
            "#99d6cf"
        )

    ax.axhline(13, color=WARNING_COLOR, linestyle="--", label="13 Hz")

    ax.axhline(30, color=REMOVED_COLOR, linestyle="--", label="30 Hz")

    ax.set_ylabel("Dominant frequency (Hz)")

    ax.set_title("C. IMF 1 frequency by channel")

    ax.legend()

    # Panel D: Frequency versus IMF order.
    ax = axes[1, 1]
    actual_imfs = imfs[imfs["component_type"] == "IMF"].copy()
    actual_imfs["imf_number"] = (actual_imfs["imf_index"].astype(int) + 1)
    grouped = actual_imfs.groupby("imf_number")["dominant_frequency_hz"]
    quantiles = grouped.quantile([0.25, 0.5, 0.75]).unstack()
    order = quantiles.index.to_numpy()

    ax.plot(order, quantiles[0.5], marker="o", color=EMD_COLOR, label="Median")

    ax.fill_between(
        order,
        quantiles[0.25],
        quantiles[0.75],
        color=EMD_COLOR,
        alpha=0.20,
        label="Interquartile range",
    )

    ax.set_xticks(order)

    ax.set_xlabel("IMF number")

    ax.set_ylabel("Dominant frequency (Hz)")

    ax.set_title("D. Frequency across IMF order")

    ax.legend()

    save_figure(
        fig,
        "03_real_imf_characteristics.png",
        REAL_FOOTNOTE
        + " Higher-order IMF statistics use only channels "
        + "where the corresponding component exists.",
    )


# ============================================================
# 6. FIGURE 04 — REAL EEG BAND POWER
# ============================================================


def plot_real_band_power(tables):
    """Visualize spectral changes across the complete dataset."""
    bands = tables["real_bands"]
    fig, axes = plt.subplots(2, 2, figsize=(14, 10))

    fig.suptitle("D7 — Spectral power modification in real EEG", fontweight="bold")

    # Panel A: Distribution of power changes.
    ax = axes[0, 0]
    values = [
        finite_values(bands.loc[bands["band"] == band, "power_change_db"])
        for band in BANDS
    ]
    boxplot = ax.boxplot(
        values,
        tick_labels=[band.capitalize() for band in BANDS],
        patch_artist=True,
        showfliers=True,
    )

    for index, box in enumerate(boxplot["boxes"]):

        box.set_facecolor(
            "#e9a1a1"
            if BANDS[index] in ["beta", "gamma"]
            else "#99d6cf"
        )

    ax.axhline(0, linestyle="--", color="black", linewidth=0.9)

    ax.set_ylabel("Power change (dB)")

    ax.set_title("A. Distribution of spectral changes")

    # Panel B: Median retained power.
    ax = axes[0, 1]
    medians = (bands.groupby("band")["power_retained_percent"] .median() .loc[BANDS])
    bars = ax.bar(
        [band.capitalize() for band in BANDS],
        medians,
        color=[
            REMOVED_COLOR
            if band in ["beta", "gamma"]
            else EMD_COLOR
            for band in BANDS
        ],
    )

    annotate_bars(ax, bars)

    ax.axhline(100, color=BASELINE_COLOR, linestyle="--", label="Baseline power")

    ax.set_ylim(0, max(100, medians.max()) * 1.18)

    ax.set_ylabel("Median power retained (%)")

    ax.set_title("B. Median channel-level retention")

    ax.legend()

    # Panel C: Channel-specific retention.
    matrix = bands.pivot_table(
        index="channel",
        columns="band",
        values="power_retained_percent",
        aggfunc="median",
    ).loc[CHANNELS, BANDS]

    draw_heatmap(
        axes[1, 0],
        matrix,
        "C. Retention by EEG channel",
        "Median retained power (%)",
        decimals=2,
        cmap="viridis",
        vmin=0,
        vmax=max(105, float(matrix.to_numpy().max())),
    )

    # Panel D: Rest versus auditory.
    ax = axes[1, 1]
    matrix = bands.pivot_table(
        index="recording_type",
        columns="band",
        values="power_change_db",
        aggfunc="median",
).loc[["rest", "auditory"], BANDS]
    x = np.arange(len(BANDS))

    ax.bar(x - 0.18, matrix.loc["rest"], 0.36, label="Rest", color=BASELINE_COLOR)

    ax.bar(x + 0.18, matrix.loc["auditory"], 0.36, label="Auditory", color=EMD_COLOR)

    ax.axhline(0, linewidth=0.8, color="black")

    ax.set_xticks(x, [band.capitalize() for band in BANDS])

    ax.set_ylabel("Median power change (dB)")

    ax.set_title("D. Resting versus auditory recordings")

    ax.legend()

    save_figure(
        fig,
        "04_real_band_power.png",
        REAL_FOOTNOTE
        + " Descriptive comparisons; "
        + "no statistical significance is implied.",
    )


# ============================================================
# 7. FIGURE 05 — REAL SIGNAL MODIFICATION
# ============================================================


def plot_real_signal_modification(tables):
    """Inspect waveform changes and numerical reconstruction."""
    channels = tables["real_channels"]
    summary = tables["real_summary"].iloc[0]
    fig, axes = plt.subplots(2, 2, figsize=(14, 10))

    fig.suptitle("D7 — Signal modification and numerical accuracy", fontweight="bold")

    # Panel A: Before/after SD.
    ax = axes[0, 0]
    before = channels["baseline_sd"].to_numpy()
    after = channels["cleaned_sd"].to_numpy()
    increased = after > before

    ax.scatter(
        before[~increased],
        after[~increased],
        color=EMD_COLOR,
        alpha=0.4,
        s=15,
        label="SD not increased",
    )

    ax.scatter(
        before[increased],
        after[increased],
        color=REMOVED_COLOR,
        s=36,
        label="SD increased",
    )

    maximum = max(before.max(), after.max()) * 1.05

    ax.plot(
        [0, maximum],
        [0, maximum],
        color=BASELINE_COLOR,
        linestyle="--",
        linewidth=1,
    )

    ax.set_xlim(0, maximum)
    ax.set_ylim(0, maximum)

    ax.set_xlabel("Baseline SD (µV)")
    ax.set_ylabel("After-EMD SD (µV)")

    ax.set_title(f"A. Signal amplitude: " f"{increased.sum()} SD increases")

    ax.legend()

    # Panel B: Waveform correlation.
    ax = axes[0, 1]
    correlations = finite_values(channels["baseline_cleaned_correlation"])

    ax.hist(correlations, bins=30, color=EMD_COLOR, edgecolor="white")

    median = np.median(correlations)

    ax.axvline(
        median,
        color=REMOVED_COLOR,
        linestyle="--",
        label=f"Median = {median:.3f}",
    )

    ax.set_xlabel("Baseline/EMD Pearson correlation")

    ax.set_ylabel("Count")

    ax.set_title("B. Waveform similarity")

    ax.legend()

    # Panel C: Boundary modification.
    ax = axes[1, 0]
    ratios = finite_values(channels["edge_interior_change_ratio"])

    ax.hist(ratios, bins=35, color=SECONDARY_COLOR, edgecolor="white")

    ax.axvline(1, color="black", linestyle="--", label="Equal boundary/interior RMS")

    ax.axvline(
        np.median(ratios),
        color=REMOVED_COLOR,
        linestyle=":",
        label=(f"Median = " f"{np.median(ratios):.3f}"),
    )

    ax.set_xlabel("Boundary/interior modification RMS ratio")

    ax.set_ylabel("Count")

    ax.set_title("C. Boundary versus interior modification")

    ax.legend()

    # Panel D: Numerical errors.
    ax = axes[1, 1]
    error_labels = ["Complete\nreconstruction", "Configured\nIMF removal"]
    errors = [
        float(summary["maximum_full_reconstruction_error"]),
        float(summary["maximum_removal_error"]),
    ]
    tolerance = float(summary["absolute_tolerance"])
    floor = 1e-18
    positions = np.arange(len(errors))

    ax.scatter(
        positions,
        np.maximum(errors, floor),
        s=90,
        color=[EMD_COLOR, SECONDARY_COLOR],
        zorder=3,
    )

    for position, error in zip(positions, errors):

        ax.annotate(
            f"{error:.2e}",
            (position, max(error, floor)),
            xytext=(0, 10),
            textcoords="offset points",
            ha="center",
            fontsize=9,
        )

    ax.axhline(
        tolerance,
        color=REMOVED_COLOR,
        linestyle="--",
        label=(f"Absolute tolerance: " f"{tolerance:.0e}"),
    )

    ax.set_yscale("log")

    ax.set_ylim(floor, tolerance * 10)

    ax.set_xlim(-0.6, 1.6)

    ax.set_xticks(positions, error_labels)

    ax.set_ylabel("Maximum absolute error (µV)")

    ax.set_title("D. Numerical reconstruction accuracy")

    ax.legend()

    save_figure(
        fig,
        "05_real_signal_modification.png",
        REAL_FOOTNOTE
        + " Waveform similarity is relative to D3, "
        + "not to an artifact-free reference.",
    )


# ============================================================
# 8. FIGURE 06 — COMPUTATIONAL PERFORMANCE
# ============================================================


def plot_computational_performance(tables):
    """Summarize measured EMD computational costs."""
    recordings = tables["real_recordings"]
    summary = tables["real_summary"].iloc[0]
    fig, axes = plt.subplots(2, 2, figsize=(14, 10))

    fig.suptitle(
        "D7 — Computational performance across 240 recordings",
        fontweight="bold",
    )

    # Panel A: Recording-level runtime distribution.
    ax = axes[0, 0]
    runtimes = recordings["emd_processing_time_s"].to_numpy()

    ax.hist(runtimes, bins=30, color=EMD_COLOR, edgecolor="white")

    median = np.median(runtimes)

    ax.axvline(
        median,
        color=REMOVED_COLOR,
        linestyle="--",
        label=f"Median = {median:.3f} s",
    )

    ax.set_xlabel("Core EMD runtime per recording (s)")

    ax.set_ylabel("Count")

    ax.set_title("A. Recording-level runtime")

    ax.legend()

    # Panel B: Subject-level runtime.
    ax = axes[0, 1]
    subjects = recordings.groupby("subject")["emd_processing_time_s"].sum()

    ax.bar(subjects.index, subjects.values, color=EMD_COLOR)

    ax.set_xticks(subjects.index)

    ax.set_xlabel("Participant")

    ax.set_ylabel("Total EMD runtime (s)")

    ax.set_title("B. Participant-level computational cost")

    # Panel C: Runtime versus duration.
    ax = axes[1, 0]

    for kind, color in [("rest", BASELINE_COLOR), ("auditory", EMD_COLOR)]:

        subset = recordings[recordings["recording_type"] == kind]

        ax.scatter(
            subset["duration_s"],
            subset["emd_processing_time_s"],
            color=color,
            alpha=0.60,
            s=26,
            label=kind.capitalize(),
        )

    ax.set_xlabel("Full recording duration (s)")

    ax.set_ylabel("Core EMD runtime (s)")

    ax.set_title("C. Runtime versus recording duration")

    ax.legend()

    # Panel D: Runtime breakdown.
    ax = axes[1, 1]
    labels = [
        "Data loading",
        "D3 preprocessing",
        "EMD decomposition",
        "Removal reconstruction",
        "Other validation",
    ]
    elapsed = float(summary["total_validation_time_before_export_s"])
    values = [
        float(summary["total_loading_time_s"]),
        float(summary["total_baseline_preprocessing_time_s"]),
        float(summary["total_decomposition_time_s"]),
        float(summary["total_removal_reconstruction_time_s"]),
    ]
    other = elapsed - sum(values)

    if other < 0:
        raise ValueError("Inconsistent measured runtime totals.")

    values.append(other)

    bars = ax.barh(
        labels,
        values,
        color=[
            BASELINE_COLOR,
            SECONDARY_COLOR,
            EMD_COLOR,
            "#5eead4",
            "#94a3b8",
        ],
    )

    for bar, value in zip(bars, values):

        ax.text(
            value + elapsed * 0.012,
            bar.get_y() + bar.get_height() / 2,
            f"{value:.3f} s",
            va="center",
            fontsize=9,
        )

    ax.set_xlim(0, max(values) * 1.25)

    ax.set_xlabel("Runtime (s)")

    ax.set_title(f"D. Pre-export validation: {elapsed:.2f} s")

    ax.invert_yaxis()

    save_figure(
        fig,
        "06_computational_performance.png",
        REAL_FOOTNOTE
        + " Sequential benchmark; "
        + "runtime breakdown excludes CSV export "
        + "and final terminal reporting.",
    )


# ============================================================
# 9. DETAILED REAL EEG CASE STUDIES
# ============================================================


def load_case(inventory, config, subject, experiment, session, channel):
    """Load and conventionally preprocess a selected channel."""
    selected = inventory[
        (inventory["subject"] == subject)
        & (inventory["experiment"] == experiment)
        & (inventory["session"] == session)
    ]

    if len(selected) != 1:

        raise ValueError(
            "Recording not found uniquely: "
            f"{subject}, {experiment}, {session}"
        )

    path = selected.iloc[0]["path"]
    raw = load_signal(path)
    baseline_config = deepcopy(config)
    baseline_config["preprocess"]["emd"]["enabled"] = False
    original_fs = 200
    baseline, fs = preprocess(raw, original_fs, baseline_config)
    index = CHANNELS.index(channel)

    return baseline[index].copy(), fs


def select_display_interval(removed, fs, duration_s=4.0):
    """Select the four-second interval of greatest removed RMS.

    This is a deliberately selected high-modification interval,
    not a randomly selected or representative EEG window.

    EMD is performed on the complete recording before this
    display interval is selected.
    """
    window_samples = min(int(duration_s * fs), removed.size)
    squared = removed ** 2
    cumulative = np.concatenate([np.array([0.0]), np.cumsum(squared, dtype=np.float64)])
    window_energy = (cumulative[window_samples:] - cumulative[:-window_samples])
    start = int(np.argmax(window_energy))
    end = start + window_samples

    return start, end


def plot_case_study(figure_number, case, tables, inventory, config):
    """Plot actual EEG decomposition and reconstruction."""
    (subject, experiment, session, channel, reason) = case
    recording_id = (f"s{subject:02d}_" f"ex{experiment:02d}_" f"s{session:02d}")

    print(f"\nRecomputing case: " f"{recording_id} {channel}", flush=True)

    baseline, fs = load_case(inventory, config, subject, experiment, session, channel)
    imfs, residue = decompose_channel(baseline)

    if len(imfs) == 0:
        raise ValueError(f"No IMF available for {recording_id}.")

    complete = reconstruct_channel(imfs, residue, [])
    cleaned = reconstruct_channel(imfs, residue, DROP_IMFS)

    np.testing.assert_allclose(complete, baseline, atol=ATOL, rtol=RTOL)

    removed = baseline - cleaned

    np.testing.assert_allclose(removed, imfs[0], atol=ATOL, rtol=RTOL)

    # Confirm that recomputed results agree with the
    # previously validated diagnostic CSV.
    channels = tables["real_channels"]
    diagnostic = channels[
        (channels["recording_id"] == recording_id)
        & (channels["channel"] == channel)
    ]

    assert len(diagnostic) == 1

    diagnostic = diagnostic.iloc[0]

    assert len(imfs) == int(diagnostic["n_imfs"])

    np.testing.assert_allclose(
        np.std(baseline),
        diagnostic["baseline_sd"],
        atol=ATOL,
        rtol=RTOL,
    )

    np.testing.assert_allclose(
        np.std(cleaned),
        diagnostic["cleaned_sd"],
        atol=ATOL,
        rtol=RTOL,
    )

    np.testing.assert_allclose(
        rms(removed),
        diagnostic["removed_rms"],
        atol=ATOL,
        rtol=RTOL,
    )

    first_frequency = dominant_frequency(imfs[0], fs)

    np.testing.assert_allclose(
        first_frequency,
        diagnostic["first_imf_dominant_frequency_hz"],
        atol=ATOL,
        rtol=RTOL,
    )

    # --------------------------------------------------------
    # Select a high-modification interval for display.
    # --------------------------------------------------------

    start, end = select_display_interval(removed, fs, duration_s=4.0)
    t = np.arange(baseline.size) / fs
    display_t = t[start:end]
    # --------------------------------------------------------
    # Figure layout.
    # --------------------------------------------------------
    # Show up to the first six IMFs plus the residue.
    # All available IMFs were used for reconstruction.
    displayed_imfs = min(6, len(imfs))
    decomposition_rows = (displayed_imfs + 1)
    fig = plt.figure(figsize=(15, 13))
    grid = fig.add_gridspec(decomposition_rows + 2, 2, width_ratios=[1.15, 1])

    fig.suptitle(f"D7 — {recording_id} | {channel}\n" f"{reason}", fontweight="bold")

    # --------------------------------------------------------
    # Left column: Signal comparison and decomposition.
    # --------------------------------------------------------

    ax_original = fig.add_subplot(grid[0, 0])

    ax_original.plot(
        display_t,
        baseline[start:end],
        color=BASELINE_COLOR,
        linewidth=0.8,
    )

    ax_original.set_title("Conventionally filtered EEG")

    ax_original.set_ylabel("µV")

    ax_original.tick_params(labelbottom=False)

    for index in range(displayed_imfs):

        ax = fig.add_subplot(grid[index + 1, 0], sharex=ax_original)
        component = imfs[index]
        frequency = dominant_frequency(component, fs)
        status = ("removed" if index == 0 else "retained")

        ax.plot(
            display_t,
            component[start:end],
            color=(REMOVED_COLOR if index == 0 else EMD_COLOR),
            linewidth=0.8,
        )

        ax.set_ylabel(f"IMF {index + 1}\nµV", fontsize=9)

        ax.set_title(f"{frequency:.2f} Hz peak — {status}", fontsize=9, loc="left")

        ax.tick_params(labelbottom=False)

    ax_residue = fig.add_subplot(grid[displayed_imfs + 1, 0], sharex=ax_original)

    ax_residue.plot(display_t, residue[start:end], color=SECONDARY_COLOR, linewidth=0.8)

    ax_residue.set_ylabel("Residue\nµV")

    ax_residue.set_xlabel("Recording time (s)")

    omitted = (len(imfs) - displayed_imfs)

    ax_residue.set_title(
        f"Residue retained; "
        f"{omitted} other IMFs not displayed",
        fontsize=9,
        loc="left",
    )

    # --------------------------------------------------------
    # Right column: Baseline versus reconstructed signal.
    # --------------------------------------------------------

    ax_compare = fig.add_subplot(grid[:2, 1])

    ax_compare.plot(
        display_t,
        baseline[start:end],
        color=BASELINE_COLOR,
        linewidth=0.9,
        label="D3 baseline",
        alpha=0.8,
    )

    ax_compare.plot(
        display_t,
        cleaned[start:end],
        color=EMD_COLOR,
        linewidth=0.9,
        label="D3 + EMD",
    )

    ax_compare.set_title("Waveform comparison")

    ax_compare.set_ylabel("Amplitude (µV)")

    ax_compare.set_xlabel("Recording time (s)")

    ax_compare.legend(loc="upper right", fontsize=8)

    # --------------------------------------------------------
    # PSD comparison across the full recording.
    # --------------------------------------------------------

    ax_psd = fig.add_subplot(grid[2:decomposition_rows, 1])
    f_before, psd_before = power_spectrum(baseline, fs)
    f_after, psd_after = power_spectrum(cleaned, fs)
    f_removed, psd_removed = power_spectrum(removed, fs)
    floor = np.finfo(np.float64).tiny

    ax_psd.semilogy(
        f_before,
        np.maximum(psd_before, floor),
        color=BASELINE_COLOR,
        linewidth=1.2,
        label="D3 baseline",
    )

    ax_psd.semilogy(
        f_after,
        np.maximum(psd_after, floor),
        color=EMD_COLOR,
        linewidth=1.2,
        label="D3 + EMD",
    )

    ax_psd.semilogy(
        f_removed,
        np.maximum(psd_removed, floor),
        color=REMOVED_COLOR,
        linewidth=0.9,
        alpha=0.8,
        label="Removed IMF",
    )

    ax_psd.axvspan(30, 45, color=WARNING_COLOR, alpha=0.08, label="Gamma interval")

    for boundary in [4, 8, 13, 30, 45]:

        ax_psd.axvline(boundary, color=BASELINE_COLOR, linestyle=":", linewidth=0.7)

    ax_psd.set_xlim(0.5, 50)

    ax_psd.set_xlabel("Frequency (Hz)")

    ax_psd.set_ylabel("PSD (µV²/Hz)")

    ax_psd.set_title("Full-recording Welch PSD")

    ax_psd.legend(fontsize=8)

    # --------------------------------------------------------
    # Numerical summary.
    # --------------------------------------------------------

    ax_text = fig.add_subplot(grid[decomposition_rows:, 1])

    ax_text.axis("off")

    correlation_value = diagnostic["baseline_cleaned_correlation"]
    details = (
        f"Full recording: "
        f"{baseline.size / fs:.3f} s\n"

        f"Extracted IMFs: {len(imfs)}\n"

        f"IMF 1 dominant frequency: "
        f"{first_frequency:.2f} Hz\n"

        f"Baseline SD: "
        f"{np.std(baseline):.4f} µV\n"

        f"After-EMD SD: "
        f"{np.std(cleaned):.4f} µV\n"

        f"Removed RMS: "
        f"{rms(removed):.4f} µV\n"

        f"Waveform correlation: "
        f"{correlation_value:.6f}\n"

        f"Displayed interval: "
        f"{start / fs:.3f}–"
        f"{end / fs:.3f} s\n"

        "Selection: maximum removed RMS\n"

        "Recomputed diagnostics: PASS"
    )

    ax_text.text(
        0.02,
        0.98,
        details,
        va="top",
        ha="left",
        fontsize=10,
        linespacing=1.5,
        family="monospace",
        transform=ax_text.transAxes,
    )

    filename = (f"{figure_number:02d}_case_" f"{recording_id}_{channel}.png")

    save_figure(
        fig,
        filename,
        REAL_FOOTNOTE
        + " Selected extreme case and high-modification "
        + "display interval; not representative of the "
        + "whole dataset. PSD uses the full recording.",
    )


# ============================================================
# 10. MAIN VISUALIZATION WORKFLOW
# ============================================================


def main():
    """Generate all aggregate and case-study figures."""
    start = perf_counter()

    configure_style()

    print("=" * 75)
    print("D7 SCIENTIFIC VISUALIZATIONS")
    print("=" * 75)

    print("\nLoading validated diagnostic tables...")

    tables = load_diagnostics()

    validate_diagnostics(tables)

    with CONFIG_PATH.open(encoding="utf-8") as file:

        config = yaml.safe_load(file)

    original_config = deepcopy(config)

    assert config["preprocess"]["emd"]["enabled"] is False

    assert config["preprocess"]["emd"]["drop_imfs"] == DROP_IMFS

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    # --------------------------------------------------------
    # Aggregate scientific figures.
    # --------------------------------------------------------

    print("\nGenerating aggregate figures...")

    plot_synthetic_outcomes(tables)

    plot_synthetic_spectral_effects(tables)

    plot_real_imf_characteristics(tables)

    plot_real_band_power(tables)

    plot_real_signal_modification(tables)

    plot_computational_performance(tables)

    # --------------------------------------------------------
    # Selected case-study figures.
    # --------------------------------------------------------

    print("\nLoading the real EEG recording inventory...")

    inventory = list_recordings(PROJECT_ROOT / config["paths"]["raw"])

    assert len(inventory) == 240

    for number, case in enumerate(CASE_STUDIES, start=7):

        plot_case_study(number, case, tables, inventory, config)

    assert config == original_config

    # --------------------------------------------------------
    # Verify all expected output files.
    # --------------------------------------------------------

    expected = [
        "01_synthetic_outcomes.png",
        "02_synthetic_spectral_effects.png",
        "03_real_imf_characteristics.png",
        "04_real_band_power.png",
        "05_real_signal_modification.png",
        "06_computational_performance.png",
    ]

    for number, case in enumerate(CASE_STUDIES, start=7):

        subject, experiment, session, channel, _ = case

        expected.append(
            f"{number:02d}_case_"
            f"s{subject:02d}_"
            f"ex{experiment:02d}_"
            f"s{session:02d}_"
            f"{channel}.png"
        )

    print("\nGENERATED FIGURE INVENTORY")

    total_bytes = 0

    for filename in expected:

        path = OUTPUT_DIR / filename

        if not path.is_file():

            raise FileNotFoundError(f"Missing figure: {path}")

        size = path.stat().st_size

        if size <= 0:

            raise ValueError(f"Empty figure: {path}")

        total_bytes += size

        print(f"{filename}: " f"{size / 1024:.1f} KiB")

    elapsed = perf_counter() - start

    print("\n" + "=" * 75)

    print("Aggregate figures: 6")

    print("Detailed case studies: 6")

    print("Total generated figures:", len(expected))

    print("Resolution:", DPI, "DPI")

    print("Total figure size:", f"{total_bytes / (1024 ** 2):.3f} MiB")

    print("Visualization runtime:", f"{elapsed:.3f} seconds")

    print("Original configuration preserved: PASS")

    print("Case-study numerical agreement: PASS")

    print("\nD7 SCIENTIFIC VISUALIZATION: PASS")

    print("=" * 75)

    print("Visual inspection of the generated " "figures is still required.")


if __name__ == "__main__":
    main()
