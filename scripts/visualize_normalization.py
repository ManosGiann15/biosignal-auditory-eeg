
"""Generate scientific visualisations for D6 normalisation.

Uses diagnostic CSV files produced by validate_normalization.py.

All feature values are synthetic. Recording metadata originates
from real EEG recordings, but these figures do not represent
physiological EEG findings.
"""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[1]

DIAGNOSTICS_DIR = ROOT / "results" / "diagnostics"

OUTPUT_DIR = (
    ROOT / "results" / "figures" / "normalization"
)

REFERENCE_PATH = (
    DIAGNOSTICS_DIR
    / "normalization_reference_statistics.csv"
)

SUBJECT_PATH = (
    DIAGNOSTICS_DIR
    / "normalization_subject_summary.csv"
)

SUMMARY_PATH = (
    DIAGNOSTICS_DIR
    / "normalization_validation_summary.csv"
)

DPI = 200

BLUE = "#2563eb"
ORANGE = "#d97706"
GREEN = "#15803d"
GRAY = "#64748b"

DISCLAIMER = (
    "Synthetic features - software validation only; "
    "not physiological EEG results."
)


def load_diagnostics():
    """Load and validate the D6 diagnostic files."""

    paths = [
        REFERENCE_PATH,
        SUBJECT_PATH,
        SUMMARY_PATH,
    ]

    for path in paths:
        if not path.is_file():
            raise FileNotFoundError(
                f"Missing diagnostic file: {path}\n"
                "Run python -m scripts.validate_normalization first."
            )

    reference = pd.read_csv(REFERENCE_PATH)

    subjects = pd.read_csv(SUBJECT_PATH)

    summary_table = pd.read_csv(SUMMARY_PATH)

    if len(summary_table) != 1:
        raise ValueError(
            "Expected one overall validation summary."
        )

    summary = summary_table.iloc[0]

    if summary["validation_status"] != "PASS":
        raise ValueError(
            "Full-size validation must pass before visualisation."
        )

    if summary["data_type"] != "synthetic":
        raise ValueError(
            "Expected synthetic validation results."
        )

    expected_references = int(
        summary["subject_feature_combinations"]
    )

    if len(reference) != expected_references:
        raise ValueError(
            "Incorrect reference diagnostic row count."
        )

    if len(subjects) != int(summary["subjects"]):
        raise ValueError(
            "Incorrect subject diagnostic row count."
        )

    if reference.duplicated(
        subset=["subject", "feature"]
    ).any():
        raise ValueError(
            "Duplicate subject-feature diagnostic rows."
        )

    if subjects["subject"].duplicated().any():
        raise ValueError(
            "Duplicate subject diagnostic rows."
        )

    subjects = subjects.sort_values(
        "subject"
    ).reset_index(drop=True)

    return reference, subjects, summary


def save_figure(fig, filename):
    """Add a disclaimer and save the figure."""

    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    fig.text(
        0.5,
        0.015,
        DISCLAIMER,
        ha="center",
        fontsize=9,
        color=GRAY,
    )

    fig.tight_layout(
        rect=[0, 0.045, 1, 0.94]
    )

    path = OUTPUT_DIR / filename

    fig.savefig(
        path,
        dpi=DPI,
        bbox_inches="tight",
        facecolor="white",
    )

    plt.close(fig)

    print(f"Saved: {path}")

    return path


def plot_reference_windows(subjects):
    """Visualise resting and auditory window availability."""

    positions = np.arange(len(subjects))

    labels = [
        f"{int(subject):02d}"
        for subject in subjects["subject"]
    ]

    fig, ax = plt.subplots(
        figsize=(12, 5)
    )

    width = 0.38

    ax.bar(
        positions - width / 2,
        subjects["rest_windows"],
        width=width,
        color=BLUE,
        label="Resting windows",
    )

    ax.bar(
        positions + width / 2,
        subjects["auditory_windows"],
        width=width,
        color=ORANGE,
        label="Auditory windows",
    )

    ax.set_xticks(
        positions,
        labels,
    )

    ax.set_xlabel("Participant")

    ax.set_ylabel("Number of windows")

    ax.set_ylim(
        0,
        max(
            subjects["rest_windows"].max(),
            subjects["auditory_windows"].max(),
        ) * 1.18,
    )

    ax.legend(loc="upper right")

    ax.grid(
        axis="y",
        alpha=0.25,
    )

    fig.suptitle(
        "D6: Participant-specific reference window availability",
        fontsize=14,
        fontweight="bold",
    )

    save_figure(
        fig,
        "01_reference_window_counts.png",
    )


def plot_reference_statistics(reference):
    """Compare resting statistics before and after normalisation."""

    means_before = reference[
        "rest_mean_before"
    ].to_numpy()

    means_after = reference[
        "rest_mean_after"
    ].to_numpy()

    sd_before = reference[
        "rest_sd_before"
    ].to_numpy()

    sd_after = reference[
        "rest_sd_after"
    ].to_numpy()

    fig, axes = plt.subplots(
        2,
        2,
        figsize=(12, 8),
    )

    axes[0, 0].hist(
        means_before,
        bins=40,
        color=BLUE,
        edgecolor="white",
    )

    axes[0, 0].axvline(
        0,
        color="black",
        linestyle="--",
        linewidth=1.2,
        label="Target mean = 0",
    )

    axes[0, 0].set_title(
        "Resting means before normalisation"
    )

    axes[0, 0].set_xlabel(
        "Resting feature mean"
    )

    axes[0, 0].set_ylabel(
        "Subject-feature combinations"
    )

    axes[0, 0].legend()

    axes[0, 1].hist(
        means_after,
        bins=40,
        color=GREEN,
        edgecolor="white",
    )

    axes[0, 1].axvline(
        0,
        color="black",
        linestyle="--",
        linewidth=1.2,
        label="Target mean = 0",
    )

    axes[0, 1].set_title(
        "Resting means after normalisation"
    )

    axes[0, 1].set_xlabel(
        "Normalised resting mean"
    )

    axes[0, 1].ticklabel_format(
        axis="x",
        style="sci",
        scilimits=(0, 0),
    )

    axes[0, 1].legend()

    axes[1, 0].hist(
        sd_before,
        bins=40,
        color=ORANGE,
        edgecolor="white",
    )

    axes[1, 0].axvline(
        1,
        color="black",
        linestyle="--",
        linewidth=1.2,
        label="Target SD = 1",
    )

    axes[1, 0].set_title(
        "Resting SDs before normalisation"
    )

    axes[1, 0].set_xlabel(
        "Population standard deviation"
    )

    axes[1, 0].set_ylabel(
        "Subject-feature combinations"
    )

    axes[1, 0].legend()

    # Plot deviations from the expected SD rather than
    # a histogram of values indistinguishable from 1.
    expected_sd = np.where(
        sd_before == 0.0,
        0.0,
        1.0,
    )

    sd_deviation = sd_after - expected_sd

    axes[1, 1].hist(
        sd_deviation,
        bins=40,
        color=GREEN,
        edgecolor="white",
    )

    axes[1, 1].axvline(
        0,
        color="black",
        linestyle="--",
        linewidth=1.2,
        label="Target deviation = 0",
    )

    axes[1, 1].set_title(
        "Resting SD deviations after normalisation"
    )

    axes[1, 1].set_xlabel(
        "Observed SD - expected SD"
    )

    axes[1, 1].ticklabel_format(
        axis="x",
        style="sci",
        scilimits=(0, 0),
    )

    axes[1, 1].legend()

    for ax in axes.flat:
        ax.grid(
            axis="y",
            alpha=0.20,
        )

    fig.suptitle(
        "D6: Resting reference statistics before and after normalisation",
        fontsize=14,
        fontweight="bold",
    )

    save_figure(
        fig,
        "02_reference_statistics_before_after.png",
    )


def plot_numerical_accuracy(summary):
    """Compare maximum errors with the validation tolerance."""

    labels = [
        "NumPy mean comparison",
        "NumPy SD comparison",
        "Transformation comparison",
        "Normalised resting mean",
        "Normalised resting SD error",
    ]

    values = np.array(
        [
            summary["maximum_numpy_mean_error"],
            summary["maximum_numpy_sd_error"],
            summary["maximum_transformation_error"],
            summary["maximum_normalised_rest_mean"],
            summary["maximum_normalised_rest_sd_error"],
        ],
        dtype=np.float64,
    )

    tolerance = float(
        summary["absolute_tolerance"]
    )

    if tolerance <= 0:
        raise ValueError(
            "Validation tolerance must be positive."
        )

    if not np.isfinite(values).all():
        raise ValueError(
            "Non-finite diagnostic errors."
        )

    if (values < 0).any():
        raise ValueError(
            "Absolute diagnostic errors cannot be negative."
        )

    fig, ax = plt.subplots(
        figsize=(11, 5.5)
    )

    positions = np.arange(len(labels))

    positive_values = values[values > 0]

    if positive_values.size:
        lower_limit = min(
            positive_values.min(),
            tolerance,
        ) / 10

    else:
        lower_limit = tolerance / 1e6

    upper_limit = max(
        float(values.max()),
        tolerance,
    ) * 10

    # A true zero cannot be plotted on a logarithmic
    # axis. Display it at the lower plotting boundary
    # and explicitly label it as zero.
    display_values = np.where(
        values == 0,
        lower_limit,
        values,
    )

    for position, actual, displayed in zip(
        positions,
        values,
        display_values,
    ):
        ax.hlines(
            position,
            lower_limit,
            displayed,
            color=GREEN,
            linewidth=3,
        )

        ax.scatter(
            displayed,
            position,
            color=GREEN,
            s=65,
            zorder=3,
        )

        ax.annotate(
            f"{actual:.2e}",
            (displayed, position),
            xytext=(8, 8),
            textcoords="offset points",
            fontsize=9,
        )

    ax.axvline(
        tolerance,
        color=ORANGE,
        linestyle="--",
        linewidth=2,
        label=f"Absolute tolerance: {tolerance:.0e}",
    )

    ax.set_xscale("log")

    ax.set_xlim(
        lower_limit,
        upper_limit,
    )

    ax.set_yticks(
        positions,
        labels,
    )

    ax.invert_yaxis()

    ax.set_xlabel(
        "Maximum absolute error (log scale)"
    )

    ax.grid(
        axis="x",
        which="both",
        alpha=0.25,
    )

    ax.legend(loc="lower right")

    fig.suptitle(
        "D6: Independent mathematical verification",
        fontsize=14,
        fontweight="bold",
    )

    save_figure(
        fig,
        "03_numerical_accuracy.png",
    )


def plot_reference_independence(summary):
    """Visualise the mandatory independence checks."""

    mean_changes = [
        float(summary["stimulation_mean_change"]),
        float(summary["other_subject_mean_change"]),
    ]

    sd_changes = [
        float(summary["stimulation_sd_change"]),
        float(summary["other_subject_sd_change"]),
    ]

    titles = [
        "Stimulation independence",
        "Participant independence",
    ]

    descriptions = [
        "All auditory features multiplied by 1,000",
        "Subject 20 features multiplied by 1,000",
    ]

    fig, axes = plt.subplots(
        1,
        2,
        figsize=(12, 5),
    )

    tolerance = float(
        summary["absolute_tolerance"]
    )

    for index, ax in enumerate(axes):

        changes = [
            mean_changes[index],
            sd_changes[index],
        ]

        limit = max(
            tolerance,
            max(changes),
        )

        ax.bar(
            [0, 1],
            changes,
            color=[BLUE, ORANGE],
            width=0.5,
        )

        ax.set_xticks(
            [0, 1],
            ["Mean change", "SD change"],
        )

        ax.set_ylim(
            0,
            limit * 1.25,
        )

        for position, value in enumerate(changes):

            ax.scatter(
                position,
                value,
                color=GREEN if value == 0 else ORANGE,
                s=70,
                zorder=3,
                clip_on=False,
            )

            ax.annotate(
                f"{value:.2e}",
                (position, value),
                xytext=(0, 12),
                textcoords="offset points",
                ha="center",
                fontsize=11,
                fontweight="bold",
            )

        ax.set_title(
            titles[index]
            + "\n"
            + descriptions[index],
            fontsize=11,
        )

        ax.set_ylabel(
            "Maximum absolute reference change"
        )

        ax.ticklabel_format(
            axis="y",
            style="sci",
            scilimits=(0, 0),
        )

        ax.grid(
            axis="y",
            alpha=0.25,
        )

        passed = all(
            value == 0.0
            for value in changes
        )

        ax.text(
            0.5,
            0.85,
            "PASS: exactly unchanged"
            if passed
            else "Reference change detected",
            transform=ax.transAxes,
            ha="center",
            color=GREEN if passed else ORANGE,
            fontsize=12,
            fontweight="bold",
        )

    fig.suptitle(
        "D6: Resting reference independence tests",
        fontsize=14,
        fontweight="bold",
    )

    save_figure(
        fig,
        "04_reference_independence.png",
    )


def plot_subject_diagnostics(subjects):
    """Visualise reference variability and normalised values."""

    positions = np.arange(len(subjects))

    labels = [
        f"{int(subject):02d}"
        for subject in subjects["subject"]
    ]

    minimum_sd = subjects[
        "minimum_rest_sd"
    ].to_numpy()

    maximum_sd = subjects[
        "maximum_rest_sd"
    ].to_numpy()

    maximum_values = subjects[
        "maximum_absolute_normalised_value"
    ].to_numpy()

    fig, axes = plt.subplots(
        3,
        1,
        figsize=(12, 10),
    )

    # Resting reference SD range.
    axes[0].vlines(
        positions,
        minimum_sd,
        maximum_sd,
        color=GRAY,
        linewidth=2,
    )

    axes[0].scatter(
        positions,
        minimum_sd,
        color=BLUE,
        label="Minimum resting SD",
    )

    axes[0].scatter(
        positions,
        maximum_sd,
        color=ORANGE,
        label="Maximum resting SD",
    )

    axes[0].set_ylabel(
        "Resting SD"
    )

    axes[0].set_title(
        "Range of resting reference SDs across 170 features"
    )

    axes[0].legend()

    # Maximum absolute normalised feature value.
    axes[1].bar(
        positions,
        maximum_values,
        color=BLUE,
    )

    axes[1].set_ylabel(
        "Maximum absolute value"
    )

    axes[1].set_title(
        "Maximum absolute normalised feature value per participant"
    )

    # Normalised resting statistics errors.
    axes[2].plot(
        positions,
        subjects["maximum_absolute_rest_mean"],
        marker="o",
        color=BLUE,
        label="Maximum absolute resting mean",
    )

    axes[2].plot(
        positions,
        subjects["maximum_rest_sd_error"],
        marker="s",
        color=ORANGE,
        label="Maximum resting SD error",
    )

    axes[2].set_ylabel(
        "Maximum absolute error"
    )

    axes[2].set_title(
        "Normalised resting statistics: numerical errors"
    )

    axes[2].ticklabel_format(
        axis="y",
        style="sci",
        scilimits=(0, 0),
    )

    axes[2].legend()

    for ax in axes:
        ax.set_xticks(
            positions,
            labels,
        )

        ax.set_xlabel("Participant")

        ax.grid(
            axis="y",
            alpha=0.25,
        )

    fig.suptitle(
        "D6: Participant-level normalisation diagnostics",
        fontsize=14,
        fontweight="bold",
    )

    save_figure(
        fig,
        "05_subject_diagnostics.png",
    )


def main():
    """Generate all D6 validation figures."""

    print("=" * 70)
    print("D6 RESTING-STATE NORMALISATION VISUALISATIONS")
    print("SYNTHETIC FEATURES - NOT PHYSIOLOGICAL RESULTS")
    print("=" * 70)

    reference, subjects, summary = load_diagnostics()

    print(
        f"Reference diagnostic rows: {len(reference)}"
    )

    print(
        f"Participants: {len(subjects)}"
    )

    print(
        f"Validation status: {summary['validation_status']}"
    )

    plot_reference_windows(subjects)

    plot_reference_statistics(reference)

    plot_numerical_accuracy(summary)

    plot_reference_independence(summary)

    plot_subject_diagnostics(subjects)

    print("\n" + "=" * 70)
    print("D6 VISUALISATION GENERATION: COMPLETE")
    print("Five figures generated successfully.")
    print(f"Output directory: {OUTPUT_DIR}")
    print("=" * 70)


if __name__ == "__main__":
    main()
