"""F8: physiological sanity check of the real features.

    python -m scripts.check_physiology

Needs the feature table of F7 (python -m src.features.build).
Writes results/physiology/report.txt and figures in results/figures/physiology/.

1. Alpha power with eyes closed vs open.
2. Muscle noise (gamma) and eye movements (kurtosis, delta).
3. Device interference: spectra of bone conduction vs in-ear, up to 100 Hz.
"""

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.ndimage import median_filter
from scipy.signal import welch

from src.data.loader import list_recordings, load_signal
from src.features.build import recordings_directory, table_path
from src.features.spectral import (
    SAMPLING_FREQUENCY,
    CHANNELS,
    PROJECT_ROOT,
    load_config,
)
from src.figure_style import (
    CONDUCTION_COLORS,
    CONDUCTION_LABELS,
    CONDUCTION_LINESTYLES,
    EXPERIMENTS,
    FULL_WIDTH,
    save_figure,
    use_style,
)
from src.preprocess.pipeline import detrend_signal
from src.preprocess.windowing import truncate_signal


# A window is a muscle candidate when its gamma power is this many times
# the typical (median) value of the same subject and channel
MUSCLE_FACTOR = 4

# Excess kurtosis above this suggests blinks or other sharp transients
KURTOSIS_LIMIT = 5

# A narrow spectral peak stands this far above its neighbourhood
PEAK_DB = 10

# Bands for the raw spectra. Above 45 Hz the features cannot see anything.
RAW_BANDS = {
    "1-4": (1, 4),
    "4-8": (4, 8),
    "8-13": (8, 13),
    "13-30": (13, 30),
    "30-45": (30, 45),
    "55-95": (55, 95),
}


# ==================================================
# 1. Alpha: eyes closed vs eyes open
# ==================================================

def alpha_check(table):
    """Per channel: in how many subjects alpha rises when the eyes close."""

    rest = table[table["experiment"].isin([1, 2])]
    results = []

    for channel in CHANNELS:

        for family in ("abspower", "relpower"):

            column = f"{family}__{channel}__alpha"
            values = rest.groupby(["subject", "experiment"])[column].mean()
            values = values.unstack("experiment").dropna()
            difference = values[2] - values[1]

            results.append({
                "channel": channel,
                "feature": family,
                "subjects_higher_closed": int((difference > 0).sum()),
                "subjects": len(difference),
                # abspower is log10, so this is a power ratio
                "median_change": (
                    10 ** difference.median()
                    if family == "abspower"
                    else difference.median()
                ),
            })

    return pd.DataFrame(results)


# ==================================================
# 2. Muscle noise and eye movements
# ==================================================

def artefact_check(table):
    """Gamma, delta and kurtosis per channel and recording type."""

    group = table["experiment"].map(
        lambda e: EXPERIMENTS[e][1] or EXPERIMENTS[e][0]
    )
    results = []

    for channel in CHANNELS:

        gamma = table[f"abspower__{channel}__gamma"]
        typical = gamma.groupby(table["subject"]).transform("median")

        values = pd.DataFrame({
            "group": group,
            "gamma_rel": table[f"relpower__{channel}__gamma"],
            "delta_rel": table[f"relpower__{channel}__delta"],
            "muscle_windows_%": 100 * (gamma > typical + np.log10(MUSCLE_FACTOR)),
            "sharp_windows_%": 100 * (
                table[f"stats__{channel}__kurtosis"] > KURTOSIS_LIMIT
            ),
        })

        summary = values.groupby("group").mean().reset_index()
        summary.insert(0, "channel", channel)
        results.append(summary)

    return pd.concat(results, ignore_index=True)


def side_vs_midline_gamma(table):
    """Subjects with more relative gamma at T7/F8 than at Cz/P4."""

    means = table.groupby("subject")[
        [f"relpower__{channel}__gamma" for channel in CHANNELS]
    ].mean()

    side = means[["relpower__T7__gamma", "relpower__F8__gamma"]].mean(axis=1)
    middle = means[["relpower__Cz__gamma", "relpower__P4__gamma"]].mean(axis=1)

    return int((side > middle).sum()), len(means)


# ==================================================
# 3. Device interference: raw spectra up to 100 Hz
# ==================================================

def raw_spectrum(signal, fs):
    """PSD in dB of the detrended but otherwise unfiltered recording.

    The 1-45 Hz filter of D3 would hide interference above 45 Hz.
    """

    frequencies, psd = welch(
        detrend_signal(signal), fs=fs, nperseg=int(4 * fs), axis=-1
    )

    return frequencies, 10 * np.log10(psd + 1e-20)


def narrow_peaks(frequencies, psd_db):
    """True where one channel has a narrow peak (mains 50 Hz ignored)."""

    baseline = median_filter(psd_db, size=21, mode="nearest")  # 5 Hz wide

    usable = (
        (frequencies >= 5)
        & (frequencies <= 99)
        & ~((frequencies >= 48) & (frequencies <= 52))
    )

    return usable & (psd_db - baseline > PEAK_DB)


def music_spectra(recordings, config):
    """Spectrum of every music recording: {(subject, experiment): dB}."""

    spectra = {}

    for _, recording in recordings.iterrows():

        experiment = int(recording["experiment"])

        if experiment < 5:
            continue

        signal = truncate_signal(
            load_signal(recording["path"]),
            SAMPLING_FREQUENCY,
            config["preprocess"]["max_duration_s"],
        )

        frequencies, psd_db = raw_spectrum(signal, SAMPLING_FREQUENCY)
        spectra[(recording["subject"], experiment)] = psd_db

    return frequencies, spectra


def conduction_means(spectra):
    """Mean spectrum per subject for in-ear and for bone conduction."""

    means = {}

    for conduction in ("in_ear", "bone"):

        by_subject = {}

        for (subject, experiment), psd_db in spectra.items():
            if EXPERIMENTS[experiment][1] == conduction:
                by_subject.setdefault(subject, []).append(psd_db)

        # shape (n_subjects, n_channels, n_frequencies)
        means[conduction] = np.array(
            [np.mean(by_subject[s], axis=0) for s in sorted(by_subject)]
        )

    return means


def band_differences(frequencies, means):
    """Bone minus in-ear per channel and band, paired within subject."""

    difference = means["bone"] - means["in_ear"]
    results = []

    for c, channel in enumerate(CHANNELS):

        for band, (low, high) in RAW_BANDS.items():

            in_band = (frequencies >= low) & (frequencies <= high)
            per_subject = difference[:, c][:, in_band].mean(axis=1)

            results.append({
                "channel": channel,
                "band_Hz": band,
                "median_bone_minus_inear_dB": np.median(per_subject),
                "subjects_higher_bone": int((per_subject > 0).sum()),
                "subjects": len(per_subject),
            })

    return pd.DataFrame(results)


def peak_counts(frequencies, spectra):
    """Recordings with narrow peaks, and the most common peak frequencies."""

    results = []

    for conduction in ("in_ear", "bone"):

        selected = [
            psd_db for (_, experiment), psd_db in spectra.items()
            if EXPERIMENTS[experiment][1] == conduction
        ]

        for c, channel in enumerate(CHANNELS):

            found = np.array(
                [narrow_peaks(frequencies, p[c]) for p in selected]
            )
            per_frequency = found.sum(axis=0)
            top = np.argsort(per_frequency)[::-1][:3]

            results.append({
                "conduction": conduction,
                "channel": channel,
                "recordings_with_peak": int(found.any(axis=1).sum()),
                "recordings": len(selected),
                "most_common_Hz (count)": ", ".join(
                    f"{frequencies[i]:g} ({per_frequency[i]})"
                    for i in top if per_frequency[i] > 0
                ),
            })

    return pd.DataFrame(results)


# ==================================================
# 4. Figures
# ==================================================

def plot_alpha(table):

    rest = table[table["experiment"].isin([1, 2])]
    fig, axes = plt.subplots(1, 4, figsize=(FULL_WIDTH, 2.6), sharey=True)

    for ax, channel in zip(axes, CHANNELS):

        column = f"relpower__{channel}__alpha"
        values = rest.groupby(["subject", "experiment"])[column].mean()

        for _, row in values.unstack("experiment").iterrows():
            ax.plot([0, 1], [row[1], row[2]], color="0.5", marker="o", ms=2)

        ax.set_title(channel)
        ax.set_xticks([0, 1], ["Open", "Closed"])

    axes[0].set_ylabel("Relative alpha power")
    save_figure(fig, "alpha_eyes", folder="physiology", close=True)


def plot_spectra(frequencies, means):

    fig, axes = plt.subplots(2, 2, figsize=(FULL_WIDTH, 4.6), sharex=True)

    for c, (ax, channel) in enumerate(zip(axes.flat, CHANNELS)):

        for conduction, values in means.items():
            ax.plot(
                frequencies,
                np.median(values[:, c], axis=0),
                color=CONDUCTION_COLORS[conduction],
                linestyle=CONDUCTION_LINESTYLES[conduction],
                label=CONDUCTION_LABELS[conduction],
            )

        ax.set_title(channel)
        ax.axvspan(45, 100, color="0.9", zorder=0)  # removed by D3

    axes[0, 0].legend()
    for ax in axes[1]:
        ax.set_xlabel("Frequency (Hz)")
    for ax in axes[:, 0]:
        ax.set_ylabel("PSD (dB)")

    save_figure(fig, "bone_vs_inear_spectra", folder="physiology", close=True)


# ==================================================
# 5. Run
# ==================================================

def main():

    config = load_config()
    path = table_path(config)

    if not path.exists():
        raise FileNotFoundError(
            f"{path} not found. Run: python -m src.features.build"
        )

    table = pd.read_parquet(path)
    recordings = list_recordings(recordings_directory(config))
    frequencies, spectra = music_spectra(recordings, config)
    means = conduction_means(spectra)
    higher, subjects = side_vs_midline_gamma(table)

    sections = [
        ("1. ALPHA, EYES CLOSED vs OPEN (abspower change is a ratio)",
         alpha_check(table).to_string(index=False, float_format="%.3f")),
        ("2. MUSCLE AND EYE ARTEFACTS (means over windows)",
         artefact_check(table).to_string(index=False, float_format="%.3f")),
        ("   Relative gamma higher at T7/F8 than at Cz/P4",
         f"{higher} of {subjects} subjects"),
        ("3a. BONE minus IN-EAR, unfiltered spectra",
         band_differences(frequencies, means).to_string(
             index=False, float_format="%.2f")),
        (f"3b. NARROW PEAKS more than {PEAK_DB} dB above the neighbourhood",
         peak_counts(frequencies, spectra).to_string(index=False)),
    ]

    report = "\n\n".join(f"{title}\n{body}" for title, body in sections)

    output = PROJECT_ROOT / "results" / "physiology"
    output.mkdir(parents=True, exist_ok=True)
    (output / "report.txt").write_text(report + "\n", encoding="utf-8")

    use_style()
    plot_alpha(table)
    plot_spectra(frequencies, means)

    print(report)
    print(f"\nSaved: {output / 'report.txt'}")
    print("Figures: results/figures/physiology/")


if __name__ == "__main__":
    main()
