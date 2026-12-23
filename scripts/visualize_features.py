"""F10: figures of band power and connectivity, in the shared style (M1).

    python -m scripts.visualize_features

Needs the feature table of F7 (python -m src.features.build).
Writes in results/figures/features/:

- band_relpower.png, band_abspower.png: one box per experiment, with one dot per
  subject, for every band (rows) and channel (columns).
- connectivity_coh.png, connectivity_plv.png, connectivity_wpli.png: 4x4 matrices
  per band (rows) and condition (columns).

The figures use the feature values as they are (no rest normalisation), so that
they can be read in physical units: relative power from 0 to 1, absolute power
as log10 of the power. Recordings in `exclude_recordings` are left out.
"""

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.patches import Patch

from src.features.build import table_path
from src.features.connectivity import PAIR_NAMES
from src.features.spectral import CHANNELS, CONFIG_PATH, FREQUENCY_BANDS, load_config
from src.figure_style import (
    CONDITION_COLORS,
    CONDITION_LABELS,
    CONDUCTION_HATCHES,
    EXPERIMENTS,
    FULL_WIDTH,
    experiment_color,
    save_figure,
    use_style,
)
from src.stats.feature_stats import drop_excluded

BANDS = list(FREQUENCY_BANDS)
CONDITIONS = ["rest_open", "rest_closed", "native", "non_native", "neutral"]

# Box positions: rest, then in-ear music, then bone-conduction music
POSITIONS = {1: 0, 2: 1, 5: 2.5, 6: 3.5, 7: 4.5, 8: 6, 9: 7, 10: 8}
GROUPS = {"Rest": 0.5, "In-ear": 3.5, "Bone": 7}

CONNECTIVITY = {
    "coh": "Coherence",
    "plv": "Phase-locking value (PLV)",
    "wpli": "Weighted phase-lag index (wPLI)",
}


# ==================================================
# 1. One value per subject and experiment
# ==================================================

def subject_means(table):
    """Mean of every feature per subject and experiment.

    The three rest sessions are averaged first, so each recording counts once.
    """
    columns = [c for c in table.columns if "__" in c]

    per_recording = table.groupby(["subject", "experiment", "session"])[columns].mean()
    per_subject = per_recording.groupby(["subject", "experiment"]).mean()

    return per_subject


def connectivity_matrix(means, family, band, condition):
    """4x4 matrix (mean over subjects) of one measure, band and condition.

    The diagonal is empty: a channel is not compared with itself.
    """
    experiments = [e for e, (name, _) in EXPERIMENTS.items() if name == condition]
    matrix = np.full((len(CHANNELS), len(CHANNELS)), np.nan)

    for pair in PAIR_NAMES:
        first, second = pair.split("-")
        column = f"{family}__{pair}__{band}"

        # first the subjects of each experiment, then the experiments of the condition
        value = np.mean([
            means.xs(experiment, level="experiment")[column].mean()
            for experiment in experiments
        ])

        i, j = CHANNELS.index(first), CHANNELS.index(second)
        matrix[i, j] = matrix[j, i] = value

    return matrix


# ==================================================
# 2. Band power
# ==================================================

def legend_handles():
    handles = [
        Patch(facecolor=CONDITION_COLORS[c], edgecolor="black", linewidth=0.6,
              label=CONDITION_LABELS[c])
        for c in CONDITIONS
    ]
    handles.append(
        Patch(facecolor="white", edgecolor="black", linewidth=0.6,
              hatch=CONDUCTION_HATCHES["bone"], label="Bone conduction")
    )
    return handles


def plot_band_power(means, family, label):
    """Boxes per experiment and one dot per subject. Rows: bands. Columns: channels."""

    rng = np.random.default_rng(42)
    fig, axes = plt.subplots(
        len(BANDS), len(CHANNELS), figsize=(FULL_WIDTH, 7.6),
        sharex=True, squeeze=False,
    )

    for row, band in enumerate(BANDS):
        for col, channel in enumerate(CHANNELS):

            ax = axes[row, col]
            column = f"{family}__{channel}__{band}"

            for experiment, position in POSITIONS.items():

                values = means.xs(experiment, level="experiment")[column].dropna()

                box = ax.boxplot(
                    values, positions=[position], widths=0.8, patch_artist=True,
                    showfliers=False, medianprops={"color": "black", "linewidth": 1.2},
                    whiskerprops={"linewidth": 0.7}, capprops={"linewidth": 0.7},
                    boxprops={"linewidth": 0.7},
                )
                patch = box["boxes"][0]
                patch.set_facecolor(experiment_color(experiment))
                patch.set_alpha(0.55)
                patch.set_hatch(CONDUCTION_HATCHES[EXPERIMENTS[experiment][1] or "in_ear"])

                ax.scatter(
                    position + rng.uniform(-0.25, 0.25, len(values)), values,
                    s=4, color="black", alpha=0.6, linewidths=0, zorder=3,
                )

            if row == 0:
                ax.set_title(channel)
            if col == 0:
                ax.set_ylabel(f"{band.capitalize()}\n{label}")

            ax.set_xticks(list(GROUPS.values()), list(GROUPS) if row == len(BANDS) - 1
                          else [""] * len(GROUPS))
            ax.set_xlim(-0.8, 8.8)

    fig.legend(handles=legend_handles(), loc="outside upper center", ncols=3)

    return fig


# ==================================================
# 3. Connectivity
# ==================================================

def plot_connectivity(means, family):
    """4x4 matrices. Rows: bands. Columns: conditions. One colour scale per band."""

    fig, axes = plt.subplots(
        len(BANDS), len(CONDITIONS), figsize=(FULL_WIDTH, 7.4), squeeze=False,
    )

    for row, band in enumerate(BANDS):

        matrices = [
            connectivity_matrix(means, family, band, condition)
            for condition in CONDITIONS
        ]
        low = min(np.nanmin(m) for m in matrices)
        high = max(np.nanmax(m) for m in matrices)

        for col, matrix in enumerate(matrices):

            ax = axes[row, col]
            image = ax.imshow(matrix, vmin=low, vmax=high)
            ax.grid(False)

            ax.set_xticks(range(len(CHANNELS)), CHANNELS if row == len(BANDS) - 1
                          else [""] * len(CHANNELS), rotation=90, fontsize=6)
            ax.set_yticks(range(len(CHANNELS)), CHANNELS if col == 0
                          else [""] * len(CHANNELS), fontsize=6)
            ax.tick_params(length=0)

            for i in range(len(CHANNELS)):
                for j in range(len(CHANNELS)):
                    if i != j:
                        middle = (low + high) / 2
                        ax.text(j, i, f"{matrix[i, j]:.2f}".lstrip("0"),
                                ha="center", va="center", fontsize=5.5,
                                color="white" if matrix[i, j] < middle else "black")

            if row == 0:
                ax.set_title(CONDITION_LABELS[CONDITIONS[col]].replace(", ", ",\n")
                             .replace(" song", "\nsong").replace(" music", "\nmusic"),
                             fontsize=7)
            if col == 0:
                ax.set_ylabel(band.capitalize(), fontsize=8)

        fig.colorbar(image, ax=axes[row].tolist(), shrink=0.8, pad=0.02)

    fig.suptitle(f"{CONNECTIVITY[family]}, mean over subjects "
                 "(music: in-ear and bone together)", fontsize=9)

    return fig


# ==================================================
# 4. Run
# ==================================================

def make_figures(table, folder="features"):
    """Draw and save every figure. Returns the saved paths."""

    means = subject_means(table)
    use_style()
    paths = []

    for family, label, name in (
        ("relpower", "relative power", "band_relpower"),
        ("abspower", "log10 power", "band_abspower"),
    ):
        fig = plot_band_power(means, family, label)
        paths += save_figure(fig, name, folder=folder, close=True)

    for family in CONNECTIVITY:
        fig = plot_connectivity(means, family)
        paths += save_figure(fig, f"connectivity_{family}", folder=folder, close=True)

    return paths


def main():
    parser = argparse.ArgumentParser(description="Figures of band power and connectivity.")
    parser.add_argument("--config", default=CONFIG_PATH, type=Path)
    parser.add_argument("--folder", default="features",
                        help="folder inside results/figures (or an absolute path)")
    args = parser.parse_args()

    config = load_config(args.config)
    path = table_path(config)

    if not path.exists():
        raise FileNotFoundError(f"{path} not found. Run: python -m src.features.build")

    table = drop_excluded(pd.read_parquet(path), config)

    for saved in make_figures(table, args.folder):
        print(f"Saved: {saved}")


if __name__ == "__main__":
    main()
