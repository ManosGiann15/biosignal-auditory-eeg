import argparse
import platform

from copy import deepcopy
from pathlib import Path
from time import perf_counter

import numpy as np
import pandas as pd
import scipy
import yaml
import PyEMD

from src.data.loader import (list_recordings, load_signal)

from src.preprocess.pipeline import preprocess

from src.preprocess.emd import (decompose_channel, reconstruct_channel)

from scripts.validate_emd_synthetic import (
    rms,
    correlation,
    power_spectrum,
    dominant_frequency,
    band_power,
    ratio_db,
)


# ============================================================
# CONFIGURATION
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parents[1]

CONFIG_PATH = (PROJECT_ROOT / "configs" / "default.yaml")

OUTPUT_DIR = (PROJECT_ROOT / "results" / "diagnostics")

CHANNELS = ("T7", "F8", "Cz", "P4")

FS = 200

EXPECTED_RECORDINGS = 240
EXPECTED_SUBJECTS = 20

EXPECTED_TOTAL_SAMPLES = 23_162_396

ATOL = 1e-10
RTOL = 1e-10

DROP_IMFS = [0]

EDGE_DURATION_S = 2.0


# ============================================================
# 1. COMMAND-LINE ARGUMENTS
# ============================================================


def parse_arguments():
    """Allow a small preliminary validation run."""
    parser = argparse.ArgumentParser(
        description=("Validate D7 EMD on real EEG recordings.")
    )

    parser.add_argument(
        "--limit",
        type=int,
        default=None,
        help=(
            "Process only the first N recordings. "
            "Without this option, process the entire dataset."
        ),
    )

    args = parser.parse_args()

    if args.limit is not None:

        if not 1 <= args.limit <= EXPECTED_RECORDINGS:

            parser.error("--limit must be between 1 and 240.")

    return args


# ============================================================
# 2. NUMERICAL UTILITIES
# ============================================================


def percent_change(after, before):
    """Calculate percentage change relative to baseline."""
    if before == 0:
        return np.nan

    return float(100.0 * (after - before) / before)


def retained_percent(after, before):
    """Calculate retained amplitude or power percentage."""
    if before <= 0:
        return np.nan

    return float(100.0 * after / before)


def maximum_absolute_difference(first, second):
    """Calculate the largest sample-wise absolute difference."""
    return float(np.max(np.abs(first - second)))


def recording_metadata(recording):
    """Extract consistent identifiers from a recording row."""
    subject = int(recording.subject)
    experiment = int(recording.experiment)
    session = int(recording.session)

    return {
        "subject": subject,
        "experiment": experiment,
        "session": session,
        "recording_id": (f"s{subject:02d}_" f"ex{experiment:02d}_" f"s{session:02d}"),
        "recording_type": ("rest" if experiment in (1, 2) else "auditory"),
    }


# ============================================================
# 3. CHANNEL-LEVEL SPECTRAL ANALYSIS
# ============================================================


def compare_spectral_power(baseline, cleaned, fs, bands, metadata):
    """Compare spectral power before and after IMF removal."""
    frequencies_before, psd_before = (power_spectrum(baseline, fs))
    frequencies_after, psd_after = (power_spectrum(cleaned, fs))

    np.testing.assert_array_equal(frequencies_before, frequencies_after)

    frequencies = frequencies_before
    rows = []

    for band_name, limits in bands.items():

        low_hz, high_hz = limits
        before_power = band_power(frequencies, psd_before, low_hz, high_hz)
        after_power = band_power(frequencies, psd_after, low_hz, high_hz)

        rows.append({
            **metadata,
            "band": band_name,
            "low_hz": low_hz,
            "high_hz": high_hz,
            "baseline_power": before_power,
            "cleaned_power": after_power,
            "absolute_power_change": (after_power - before_power),
            "power_retained_percent": (retained_percent(after_power, before_power)),
            "power_change_db": ratio_db(after_power, before_power),
        })

    # Additional spectral diagnostics outside the
    # conventional 1-45 Hz nominal passband.
    low_before = band_power(frequencies, psd_before, 0.0, 1.0)
    low_after = band_power(frequencies, psd_after, 0.0, 1.0)
    high_before = band_power(frequencies, psd_before, 45.0, fs / 2)
    high_after = band_power(frequencies, psd_after, 45.0, fs / 2)
    extra_metrics = {
        "power_0_1_hz_before": low_before,
        "power_0_1_hz_after": low_after,
        "power_0_1_hz_change_db": ratio_db(low_after, low_before),
        "power_45_nyquist_before": high_before,
        "power_45_nyquist_after": high_after,
        "power_45_nyquist_change_db": ratio_db(high_after, high_before),
    }

    return rows, extra_metrics


# ============================================================
# 4. IMF CHARACTERISTICS
# ============================================================


def describe_components(imfs, residue, fs, metadata):
    """Record the characteristics of every IMF and residue."""
    rows = []

    for index, component in enumerate(imfs):

        rows.append({
            **metadata,
            "component_type": "IMF",
            "imf_index": index,
            "component_name": (f"IMF_{index + 1}"),
            "removed": index in DROP_IMFS,
            "dominant_frequency_hz": (dominant_frequency(component, fs)),
            "rms": rms(component),
            "sd": float(np.std(component)),
            "peak_to_peak": float(np.ptp(component)),
        })

    rows.append({
        **metadata,
        "component_type": "residue",
        "imf_index": np.nan,
        "component_name": "residue",
        "removed": False,
        "dominant_frequency_hz": (dominant_frequency(residue, fs)),
        "rms": rms(residue),
        "sd": float(np.std(residue)),
        "peak_to_peak": float(np.ptp(residue)),
    })

    return rows


# ============================================================
# 5. SINGLE-CHANNEL VALIDATION
# ============================================================


def evaluate_channel(baseline, fs, bands, metadata):
    """Decompose, reconstruct and analyse one EEG channel."""
    original_baseline = baseline.copy()
    # --------------------------------------------------------
    # Decomposition timing
    # --------------------------------------------------------
    start = perf_counter()
    imfs, residue = decompose_channel(baseline)
    decomposition_time = (perf_counter() - start)
    # --------------------------------------------------------
    # Complete reconstruction control
    # --------------------------------------------------------
    start = perf_counter()
    complete = reconstruct_channel(imfs, residue, [])
    full_reconstruction_time = (perf_counter() - start)
    full_error = maximum_absolute_difference(complete, baseline)

    np.testing.assert_allclose(
        complete,
        baseline,
        atol=ATOL,
        rtol=RTOL,
        err_msg=("Complete EMD reconstruction failed: " f"{metadata}"),
    )

    # --------------------------------------------------------
    # Experimental first-IMF removal
    # --------------------------------------------------------

    start = perf_counter()
    cleaned = reconstruct_channel(imfs, residue, DROP_IMFS)
    removal_reconstruction_time = (perf_counter() - start)
    first_imf_available = (imfs.shape[0] > 0)

    if first_imf_available:

        expected = baseline - imfs[0]
        first_imf_frequency = dominant_frequency(imfs[0], fs)
        first_imf_rms = rms(imfs[0])

    else:

        expected = baseline.copy()
        first_imf_frequency = np.nan
        first_imf_rms = 0.0

    removal_error = maximum_absolute_difference(cleaned, expected)

    np.testing.assert_allclose(
        cleaned,
        expected,
        atol=ATOL,
        rtol=RTOL,
        err_msg=("Configured IMF removal failed: " f"{metadata}"),
    )

    np.testing.assert_array_equal(baseline, original_baseline)

    assert cleaned.shape == baseline.shape

    assert np.isfinite(cleaned).all()

    # --------------------------------------------------------
    # Waveform-level measurements
    # --------------------------------------------------------

    baseline_sd = float(np.std(baseline))
    cleaned_sd = float(np.std(cleaned))
    removed_signal = (baseline - cleaned)
    removed_rms = rms(removed_signal)
    baseline_rms = rms(baseline)
    cleaned_rms = rms(cleaned)
    waveform_correlation = correlation(cleaned, baseline)
    # The removed signal is a difference relative to
    # the baseline, not a verified artifact component.
    # --------------------------------------------------------
    # Boundary versus interior modification
    # --------------------------------------------------------
    edge_samples = int(EDGE_DURATION_S * fs)

    if baseline.size > 2 * edge_samples:

        edge_removed = np.concatenate([
            removed_signal[:edge_samples],
            removed_signal[-edge_samples:],
        ])
        interior_removed = removed_signal[edge_samples:-edge_samples]
        edge_change_rms = rms(edge_removed)
        interior_change_rms = rms(interior_removed)

        if interior_change_rms > ATOL:

            edge_interior_ratio = (edge_change_rms / interior_change_rms)

        else:

            edge_interior_ratio = np.nan

    else:

        edge_change_rms = np.nan
        interior_change_rms = np.nan
        edge_interior_ratio = np.nan

    # --------------------------------------------------------
    # Spectral and IMF diagnostics
    # --------------------------------------------------------

    band_rows, extra_metrics = (
        compare_spectral_power(baseline, cleaned, fs, bands, metadata)
    )
    imf_rows = describe_components(imfs, residue, fs, metadata)
    # --------------------------------------------------------
    # Channel summary
    # --------------------------------------------------------
    channel_row = {
        **metadata,
        "data_type": "real_eeg",
        "sampling_frequency_hz": fs,
        "samples": baseline.size,
        "duration_s": baseline.size / fs,
        "n_imfs": imfs.shape[0],
        "first_imf_available": (first_imf_available),
        "first_imf_dominant_frequency_hz": (first_imf_frequency),
        "first_imf_rms": first_imf_rms,
        "full_reconstruction_max_error": (full_error),
        "removal_max_error": removal_error,
        "baseline_sd": baseline_sd,
        "cleaned_sd": cleaned_sd,
        "sd_change_percent": percent_change(cleaned_sd, baseline_sd),
        "baseline_rms": baseline_rms,
        "cleaned_rms": cleaned_rms,
        "removed_rms": removed_rms,
        "removed_rms_relative_percent": (retained_percent(removed_rms, baseline_rms)),
        "baseline_cleaned_correlation": (waveform_correlation),
        "edge_change_rms": edge_change_rms,
        "interior_change_rms": (interior_change_rms),
        "edge_interior_change_ratio": (edge_interior_ratio),
        "decomposition_time_s": (decomposition_time),
        "full_reconstruction_time_s": (full_reconstruction_time),
        "removal_reconstruction_time_s": (removal_reconstruction_time),
        "emd_processing_time_s": (decomposition_time + removal_reconstruction_time),
        **extra_metrics,
        "software_validation": "PASS",
    }

    return (channel_row, imf_rows, band_rows, cleaned)


# ============================================================
# 6. RECORDING-LEVEL VALIDATION
# ============================================================


def evaluate_recording(recording, config):
    """Load and analyse all four channels of one recording."""
    recording_start = perf_counter()
    metadata = recording_metadata(recording)
    # --------------------------------------------------------
    # Load original EEG recording
    # --------------------------------------------------------
    start = perf_counter()
    raw = load_signal(recording.path)
    loading_time = (perf_counter() - start)
    raw = np.asarray(raw, dtype=np.float64)

    assert raw.ndim == 2

    assert raw.shape[0] == len(CHANNELS)

    assert np.isfinite(raw).all()

    original_raw = raw.copy()
    # --------------------------------------------------------
    # Conventional D3 preprocessing
    # --------------------------------------------------------
    baseline_config = deepcopy(config)
    baseline_config["preprocess"]["emd"]["enabled"] = False
    start = perf_counter()
    baseline, new_fs = preprocess(raw, FS, baseline_config)
    baseline_time = (perf_counter() - start)

    assert new_fs == FS

    assert baseline.shape == raw.shape

    assert np.isfinite(baseline).all()

    np.testing.assert_array_equal(raw, original_raw)

    # --------------------------------------------------------
    # Independent channel decomposition
    # --------------------------------------------------------

    channel_rows = []
    imf_rows = []
    band_rows = []
    cleaned_recording = np.empty_like(baseline)

    for channel_index, channel_name in enumerate(CHANNELS):

        channel_metadata = {**metadata, "channel": channel_name}
        (channel_row, current_imfs, current_bands, cleaned_channel) = evaluate_channel(
            baseline[channel_index],
            new_fs,
            config["features"]["bands"],
            channel_metadata,
        )

        channel_rows.append(channel_row)

        imf_rows.extend(current_imfs)

        band_rows.extend(current_bands)

        cleaned_recording[channel_index] = (cleaned_channel)

    # --------------------------------------------------------
    # Complete recording integrity
    # --------------------------------------------------------

    assert (cleaned_recording.shape == baseline.shape)

    assert np.isfinite(cleaned_recording).all()

    assert len(channel_rows) == 4

    np.testing.assert_array_equal(raw, original_raw)

    decomposition_time = sum(row["decomposition_time_s"] for row in channel_rows)
    removal_time = sum(row["removal_reconstruction_time_s"] for row in channel_rows)
    full_reconstruction_time = sum(
        row["full_reconstruction_time_s"]
        for row in channel_rows
    )
    emd_time = (decomposition_time + removal_time)
    recording_elapsed = (perf_counter() - recording_start)
    # --------------------------------------------------------
    # Recording summary
    # --------------------------------------------------------
    recording_row = {
        **metadata,
        "data_type": "real_eeg",
        "channels": len(CHANNELS),
        "samples_per_channel": baseline.shape[1],
        "total_samples": baseline.size,
        "duration_s": (baseline.shape[1] / new_fs),
        "total_imfs": sum(row["n_imfs"] for row in channel_rows),
        "minimum_imfs": min(row["n_imfs"] for row in channel_rows),
        "maximum_imfs": max(row["n_imfs"] for row in channel_rows),
        "missing_first_imfs": sum(
            not row["first_imf_available"]
            for row in channel_rows
        ),
        "mean_baseline_sd": float(
            np.mean([row["baseline_sd"] for row in channel_rows])
        ),
        "mean_cleaned_sd": float(np.mean([row["cleaned_sd"] for row in channel_rows])),
        "mean_removed_rms": float(
            np.mean([row["removed_rms"] for row in channel_rows])
        ),
        "maximum_full_reconstruction_error": max(
            row["full_reconstruction_max_error"]
            for row in channel_rows
        ),
        "maximum_removal_error": max(row["removal_max_error"] for row in channel_rows),
        "loading_time_s": loading_time,
        "baseline_preprocessing_time_s": (baseline_time),
        "decomposition_time_s": (decomposition_time),
        "full_reconstruction_time_s": (full_reconstruction_time),
        "removal_reconstruction_time_s": (removal_time),
        "emd_processing_time_s": emd_time,
        "validation_runtime_s": (recording_elapsed),
        "software_validation": "PASS",
    }

    return (recording_row, channel_rows, imf_rows, band_rows)


# ============================================================
# 7. FINAL DATASET INTEGRITY CHECKS
# ============================================================


def verify_results(
    recordings,
    channels,
    imfs,
    bands,
    full_dataset,
    expected_count,
    config,
):
    """Verify coverage, uniqueness and numerical correctness."""
    assert len(recordings) == expected_count

    assert len(channels) == (expected_count * len(CHANNELS))

    expected_band_rows = (
        expected_count
        * len(CHANNELS)
        * len(config["features"]["bands"])
    )

    assert len(bands) == expected_band_rows

    recording_keys = ["subject", "experiment", "session"]
    channel_keys = (recording_keys + ["channel"])

    assert not recordings.duplicated(recording_keys).any()

    assert not channels.duplicated(channel_keys).any()

    assert not bands.duplicated(channel_keys + ["band"]).any()

    assert not imfs.duplicated(channel_keys + ["component_name"]).any()

    assert (recordings["software_validation"] == "PASS").all()

    assert (channels["software_validation"] == "PASS").all()

    assert (imfs["component_type"] == "residue").sum() == len(channels)

    assert (imfs["component_type"] == "IMF").sum() == channels["n_imfs"].sum()

    assert not imfs.loc[imfs["component_type"] == "residue", "removed"].any()

    assert imfs["removed"].sum() == (channels["first_imf_available"].sum())

    required_finite = [
        "baseline_sd",
        "cleaned_sd",
        "removed_rms",
        "full_reconstruction_max_error",
        "removal_max_error",
        "decomposition_time_s",
        "emd_processing_time_s",
    ]

    assert np.isfinite(channels[required_finite].to_numpy()).all()

    assert (channels["samples"] > 0).all()

    assert (recordings["total_samples"].sum() == channels["samples"].sum())

    if full_dataset:

        assert len(recordings) == 240

        assert len(channels) == 960

        assert recordings["subject"].nunique() == 20

        assert set(recordings["subject"]) == set(range(1, 21))

        assert set(recordings["experiment"]) == {1, 2, 5, 6, 7, 8, 9, 10}

        assert (recordings["recording_type"] == "rest").sum() == 120

        assert (recordings["recording_type"] == "auditory").sum() == 120

        assert (channels["samples"].sum() == EXPECTED_TOTAL_SAMPLES)

        assert (recordings.groupby("subject").size() == 12).all()

    print("\nDataset integrity checks: PASS")


# ============================================================
# 8. OVERALL SUMMARY
# ============================================================


def build_summary(recordings, channels, imfs, bands, full_dataset, elapsed):
    """Build the overall dataset validation summary."""
    available = channels[channels["first_imf_available"]]
    mean_before = float(channels["baseline_sd"].mean())
    mean_after = float(channels["cleaned_sd"].mean())
    summary = {
        "data_type": "real_eeg",
        "validation_scope": ("full_dataset" if full_dataset else "smoke_test"),
        "python_version": platform.python_version(),
        "numpy_version": np.__version__,
        "scipy_version": scipy.__version__,
        "pyemd_version": PyEMD.__version__,
        "operating_system": platform.system(),
        "machine": platform.machine(),
        "subjects": recordings["subject"].nunique(),
        "recordings": len(recordings),
        "channel_decompositions": len(channels),
        "total_samples": int(channels["samples"].sum()),
        "total_imfs": int(channels["n_imfs"].sum()),
        "minimum_imfs": int(channels["n_imfs"].min()),
        "maximum_imfs": int(channels["n_imfs"].max()),
        "median_imfs": float(channels["n_imfs"].median()),
        "missing_first_imfs": int((~channels["first_imf_available"]).sum()),
        "first_imf_frequency_min_hz": float(
            available["first_imf_dominant_frequency_hz"].min()
        ),
        "first_imf_frequency_median_hz": float(
            available["first_imf_dominant_frequency_hz"].median()
        ),
        "first_imf_frequency_max_hz": float(
            available["first_imf_dominant_frequency_hz"].max()
        ),
        "first_imf_below_13_hz": int(
            (available["first_imf_dominant_frequency_hz"] < 13).sum()
        ),
        "first_imf_below_30_hz": int(
            (available["first_imf_dominant_frequency_hz"] < 30).sum()
        ),
        "mean_baseline_sd": mean_before,
        "mean_cleaned_sd": mean_after,
        "mean_sd_change_percent": percent_change(mean_after, mean_before),
        "channels_with_sd_increase": int(
            (channels["cleaned_sd"] > channels["baseline_sd"]).sum()
        ),
        "mean_removed_rms": float(channels["removed_rms"].mean()),
        "median_waveform_correlation": float(
            channels["baseline_cleaned_correlation"].median()
        ),
        "minimum_waveform_correlation": float(
            channels["baseline_cleaned_correlation"].min()
        ),
        "maximum_full_reconstruction_error": float(
            channels["full_reconstruction_max_error"].max()
        ),
        "maximum_removal_error": float(channels["removal_max_error"].max()),
        "total_loading_time_s": float(recordings["loading_time_s"].sum()),
        "total_baseline_preprocessing_time_s": float(
            recordings["baseline_preprocessing_time_s"].sum()
        ),
        "total_decomposition_time_s": float(channels["decomposition_time_s"].sum()),
        "total_removal_reconstruction_time_s": float(
            channels["removal_reconstruction_time_s"].sum()
        ),
        "total_emd_processing_time_s": float(channels["emd_processing_time_s"].sum()),
        "mean_emd_time_per_recording_s": float(
            recordings["emd_processing_time_s"].mean()
        ),
        "median_emd_time_per_recording_s": float(
            recordings["emd_processing_time_s"].median()
        ),
        "maximum_emd_time_per_recording_s": float(
            recordings["emd_processing_time_s"].max()
        ),
        "total_validation_time_before_export_s": (elapsed),
        "absolute_tolerance": ATOL,
        "relative_tolerance": RTOL,
        "imf_table_rows": len(imfs),
        "band_power_table_rows": len(bands),
        "validation_status": "PASS",
    }

    return pd.DataFrame([summary])


# ============================================================
# 9. TERMINAL REPORT
# ============================================================


def print_results(recordings, channels, bands, summary):
    """Display the most important scientific diagnostics."""
    print("\n" + "=" * 75)
    print("FINAL REAL EEG EMD VALIDATION SUMMARY")
    print("=" * 75)

    print(summary.T.to_string(header=False))

    print("\nIMF COUNT DISTRIBUTION")

    print(channels["n_imfs"] .value_counts() .sort_index() .to_string())

    print("\nFIRST IMF DOMINANT FREQUENCIES")

    print(
        channels.groupby("channel")[
            "first_imf_dominant_frequency_hz"
        ].describe().to_string()
    )

    print("\nCHANNEL STANDARD DEVIATIONS")

    print(
        channels.groupby("channel")[
            [
                "baseline_sd",
                "cleaned_sd",
                "removed_rms",
                "sd_change_percent",
                "baseline_cleaned_correlation",
            ]
        ].mean().to_string()
    )

    print("\nBAND POWER CHANGES")

    band_summary = bands.groupby("band", sort=False).agg(
        median_before_power=("baseline_power", "median"),
        median_after_power=("cleaned_power", "median"),
        median_change_db=("power_change_db", "median"),
        median_retained_percent=("power_retained_percent", "median"),
        minimum_retained_percent=("power_retained_percent", "min"),
        maximum_retained_percent=("power_retained_percent", "max"),
    )

    print(band_summary.to_string())

    print("\nOUT-OF-PASSBAND POWER")

    print(
        channels[
            [
                "power_0_1_hz_before",
                "power_0_1_hz_after",
                "power_45_nyquist_before",
                "power_45_nyquist_after",
            ]
        ].describe().to_string()
    )

    print("\nBOUNDARY MODIFICATION")

    print(
        channels[
            ["edge_change_rms", "interior_change_rms", "edge_interior_change_ratio"]
        ].describe().to_string()
    )

    print("\nTEN MOST MODIFIED CHANNELS BY REMOVED RMS")

    print(
        channels.nlargest(10, "removed_rms")[
            [
                "recording_id",
                "channel",
                "first_imf_dominant_frequency_hz",
                "baseline_sd",
                "cleaned_sd",
                "removed_rms",
                "baseline_cleaned_correlation",
            ]
        ].to_string(index=False)
    )

    print("\nTEN LOWEST FIRST-IMF DOMINANT FREQUENCIES")

    print(
        channels.nsmallest(10, "first_imf_dominant_frequency_hz")[
            [
                "recording_id",
                "channel",
                "n_imfs",
                "first_imf_dominant_frequency_hz",
                "removed_rms",
            ]
        ].to_string(index=False)
    )

    print("\nTEN SLOWEST EMD RECORDINGS")

    print(
        recordings.nlargest(10, "emd_processing_time_s")[
            [
                "recording_id",
                "duration_s",
                "total_imfs",
                "emd_processing_time_s",
                "validation_runtime_s",
            ]
        ].to_string(index=False)
    )


# ============================================================
# 10. SAVE DIAGNOSTIC OUTPUTS
# ============================================================


def save_results(recordings, channels, imfs, bands, summary, full_dataset):
    """Save diagnostic CSV files.

    Smoke tests use a separate directory so incomplete
    results cannot be mistaken for full-dataset validation.
    """
    if full_dataset:

        directory = OUTPUT_DIR

    else:

        directory = (OUTPUT_DIR / "emd_smoke")

    directory.mkdir(parents=True, exist_ok=True)

    tables = {
        "emd_real_recordings.csv": recordings,
        "emd_real_channels.csv": channels,
        "emd_real_imfs.csv": imfs,
        "emd_real_band_power.csv": bands,
        "emd_real_summary.csv": summary,
    }

    print("\nGENERATED FILES")

    for filename, table in tables.items():

        path = directory / filename

        table.to_csv(path, index=False)

        print(f"{path.relative_to(PROJECT_ROOT)}: " f"{len(table)} rows")


# ============================================================
# 11. MAIN VALIDATION WORKFLOW
# ============================================================


def main():
    """Validate all recordings or run a preliminary smoke test."""
    total_start = perf_counter()
    args = parse_arguments()
    full_dataset = (args.limit is None)

    with CONFIG_PATH.open(encoding="utf-8") as file:

        config = yaml.safe_load(file)

    original_config = deepcopy(config)

    assert (config["preprocess"]["emd"]["enabled"] is False)

    assert (config["preprocess"]["emd"]["drop_imfs"] == DROP_IMFS)

    assert (config["preprocess"]["target_fs"] == FS)

    raw_dir = (PROJECT_ROOT / config["paths"]["raw"])
    inventory = list_recordings(raw_dir)

    assert len(inventory) == EXPECTED_RECORDINGS

    assert (inventory["subject"].nunique() == EXPECTED_SUBJECTS)

    if not full_dataset:

        inventory = inventory.head(args.limit)

    print("=" * 75)
    print("D7 REAL EEG EMD VALIDATION")
    print("=" * 75)

    print("Data type: real EEG")

    print("Validation scope:", ("FULL DATASET" if full_dataset else "SMOKE TEST"))

    print("Python:", platform.python_version())

    print("NumPy:", np.__version__)

    print("SciPy:", scipy.__version__)

    print("PyEMD:", PyEMD.__version__)

    print("Recordings:", len(inventory))

    print("Expected channel decompositions:", len(inventory) * len(CHANNELS))

    print("Sampling frequency:", FS)
    print("Drop IMF indices:", DROP_IMFS)
    print("Duration cap applied: No")
    print("Processing mode: Sequential")
    print("Absolute tolerance:", ATOL)
    print("Relative tolerance:", RTOL)

    print("\nReal EEG has no known artifact-free reference.")

    recording_rows = []
    channel_rows = []
    imf_rows = []
    band_rows = []

    for index, recording in enumerate(inventory.itertuples(index=False), start=1):

        (
            recording_row,
            current_channels,
            current_imfs,
            current_bands,
) = evaluate_recording(recording, config)

        recording_rows.append(recording_row)

        channel_rows.extend(current_channels)

        imf_rows.extend(current_imfs)

        band_rows.extend(current_bands)

        print(
            f"[{index:03d}/{len(inventory):03d}] "
            f"{recording_row['recording_id']} | "
            f"{recording_row['duration_s']:.3f} s | "
            f"IMFs={recording_row['total_imfs']} | "
            f"EMD={recording_row['emd_processing_time_s']:.3f} s | "
            f"error={recording_row['maximum_full_reconstruction_error']:.3e} | "
            "PASS",
            flush=True,
        )

    recordings_df = pd.DataFrame(recording_rows)
    channels_df = pd.DataFrame(channel_rows)
    imfs_df = pd.DataFrame(imf_rows)
    bands_df = pd.DataFrame(band_rows)

    verify_results(
        recordings_df,
        channels_df,
        imfs_df,
        bands_df,
        full_dataset,
        len(inventory),
        config,
    )

    assert config == original_config

    elapsed = (perf_counter() - total_start)
    summary_df = build_summary(
        recordings_df,
        channels_df,
        imfs_df,
        bands_df,
        full_dataset,
        elapsed,
    )

    save_results(
        recordings_df,
        channels_df,
        imfs_df,
        bands_df,
        summary_df,
        full_dataset,
    )

    print_results(recordings_df, channels_df, bands_df, summary_df)

    total_elapsed = (perf_counter() - total_start)

    print("\nTotal validation runtime:", f"{total_elapsed:.6f} seconds")

    print("Total validation runtime:", f"{total_elapsed / 60:.6f} minutes")

    print("\n" + "=" * 75)

    if full_dataset:

        print("D7 FULL-DATASET REAL EEG VALIDATION: PASS")

    else:

        print("D7 REAL EEG SMOKE TEST: PASS")

    print("=" * 75)

    print("Complete reconstruction and configured " "component removal were verified.")

    print("Signal modification does not establish " "physiological artifact removal.")

    print("Classification effectiveness remains " "a downstream M6 investigation.")


if __name__ == "__main__":
    main()
