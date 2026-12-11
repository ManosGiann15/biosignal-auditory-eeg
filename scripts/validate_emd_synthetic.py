from copy import deepcopy
from pathlib import Path
from time import perf_counter

import numpy as np
import pandas as pd
import yaml

from scipy import signal as sp_signal

from src.preprocess.emd import (decompose_channel, reconstruct_channel)

from src.preprocess.pipeline import preprocess


PROJECT_ROOT = Path(__file__).resolve().parents[1]

CONFIG_PATH = PROJECT_ROOT / "configs" / "default.yaml"

OUTPUT_DIR = PROJECT_ROOT / "results" / "diagnostics"

FS = 200
DURATION_S = 120
SEED = 42

ATOL = 1e-10
RTOL = 1e-10

DROP_IMFS = [0]

EDGE_DURATION_S = 2.0

BURST_START_S = 45.0
BURST_END_S = 50.0


# 1. GENERAL NUMERICAL UTILITIES

def rms(values):
    """Calculate root mean square amplitude."""
    values = np.asarray(values, dtype=np.float64)

    return float(np.sqrt(np.mean(values ** 2)))


def rmse(actual, reference):
    """Calculate error relative to a known reference."""
    return rms(np.asarray(actual) - np.asarray(reference))


def correlation(actual, reference):
    """Calculate Pearson correlation.

    Return NaN when either signal is constant.
    """
    actual = np.asarray(actual)
    reference = np.asarray(reference)

    if np.std(actual) == 0:
        return np.nan

    if np.std(reference) == 0:
        return np.nan

    return float(np.corrcoef(actual, reference)[0, 1])


def snr_db(actual, reference):
    """Calculate reference-based signal-to-noise ratio.

    The error includes all departures from the reference,
    including distortion introduced by processing.

    Return NaN when the reference or error power is zero.
    """
    reference = np.asarray(reference)
    error = np.asarray(actual) - reference
    signal_power = np.mean(reference ** 2)
    error_power = np.mean(error ** 2)

    if signal_power <= 0 or error_power <= 0:
        return np.nan

    return float(10.0 * np.log10(signal_power / error_power))


def ratio_db(numerator, denominator):
    """Convert a positive power ratio to decibels."""
    if numerator <= 0 or denominator <= 0:
        return np.nan

    return float(10.0 * np.log10(numerator / denominator))


def sinusoid(t, frequency, amplitude, phase=0.0):
    """Generate a deterministic sinusoidal component."""
    return amplitude * np.sin(2.0 * np.pi * frequency * t + phase)


# 2. FREQUENCY-DOMAIN UTILITIES

def power_spectrum(values, fs):
    """Estimate power spectral density using Welch's method.

    Use four-second Hann windows with 50 percent overlap.
    """
    nperseg = min(int(4 * fs), len(values))
    frequencies, psd = sp_signal.welch(
        values,
        fs=fs,
        window="hann",
        nperseg=nperseg,
        noverlap=nperseg // 2,
        detrend="constant",
        scaling="density",
    )

    return frequencies, psd


def dominant_frequency(values, fs):
    """Return the frequency of maximum positive-frequency PSD."""
    frequencies, psd = power_spectrum(values, fs)
    positive = frequencies > 0

    if not np.any(positive):
        return np.nan

    positive_frequencies = frequencies[positive]
    positive_psd = psd[positive]

    if np.max(positive_psd) <= 0:
        return np.nan

    index = np.argmax(positive_psd)

    return float(positive_frequencies[index])


def band_power(frequencies, psd, low_hz, high_hz):
    """Integrate PSD within the requested frequency interval."""
    mask = ((frequencies >= low_hz) & (frequencies <= high_hz))

    if np.count_nonzero(mask) < 2:
        return np.nan

    return float(np.trapezoid(psd[mask], frequencies[mask]))


def sinusoidal_amplitude(values, t, frequency):
    """Estimate amplitude at a specified sinusoidal frequency.

    Projection onto sine and cosine components accounts
    for arbitrary phase.
    """
    angle = 2.0 * np.pi * frequency * t
    sine_projection = (2.0 * np.mean(values * np.sin(angle)))
    cosine_projection = (2.0 * np.mean(values * np.cos(angle)))

    return float(np.hypot(sine_projection, cosine_projection))


# 3. SYNTHETIC DISTURBANCE GENERATION

def band_limited_disturbance(
    rng,
    n_samples,
    fs,
    low_hz=25.0,
    high_hz=45.0,
    target_rms=4.0,
):
    """Generate simulated high-frequency interference.

    This is a simplified band-limited noise model,
    not a physiological model of muscle activity.
    """
    white_noise = rng.normal(loc=0.0, scale=1.0, size=n_samples)
    sos = sp_signal.butter(
        N=4,
        Wn=[low_hz, high_hz],
        btype="bandpass",
        fs=fs,
        output="sos",
    )
    disturbance = sp_signal.sosfiltfilt(sos, white_noise)
    current_rms = rms(disturbance)

    if current_rms <= 0:
        raise ValueError("Generated disturbance has zero RMS.")

    disturbance *= target_rms / current_rms

    return disturbance


# ============================================================
# 4. CONTROLLED EXPERIMENTS
# ============================================================


def build_experiments(t, fs):
    """Construct five experiments with known clean references."""
    rng = np.random.default_rng(SEED)
    n_samples = len(t)
    experiments = []
    # --------------------------------------------------------
    # A. KNOWN FREQUENCY SEPARATION
    # --------------------------------------------------------
    clean_a = (sinusoid(t, 3.0, 3.0) + sinusoid(t, 10.0, 5.0))
    fast_a = sinusoid(t, 40.0, 2.0)
    observed_a = clean_a + fast_a

    experiments.append({
        "experiment": "A_frequency_separation",
        "description": (
            "Known slow components plus a 40 Hz "
            "component designated for removal"
        ),
        "reference": clean_a,
        "observed": observed_a,
        "target_frequencies": [3.0, 10.0, 40.0],
    })

    # --------------------------------------------------------
    # B. SIMULATED MUSCLE-LIKE INTERFERENCE
    # --------------------------------------------------------

    clean_b = (sinusoid(t, 3.0, 3.0) + sinusoid(t, 10.0, 5.0) + sinusoid(t, 18.0, 1.5))
    disturbance_b = band_limited_disturbance(
        rng=rng,
        n_samples=n_samples,
        fs=fs,
        low_hz=25.0,
        high_hz=45.0,
        target_rms=4.0,
    )
    observed_b = clean_b + disturbance_b

    experiments.append({
        "experiment": "B_muscle_like_interference",
        "description": ("Continuous simulated 25-45 Hz " "band-limited interference"),
        "reference": clean_b,
        "observed": observed_b,
        "target_frequencies": [3.0, 10.0, 18.0],
    })

    # --------------------------------------------------------
    # C. TRANSIENT HIGH-FREQUENCY DISTURBANCE
    # --------------------------------------------------------

    clean_c = (sinusoid(t, 5.0, 3.0) + sinusoid(t, 10.0, 5.0))
    burst_mask = ((t >= BURST_START_S) & (t < BURST_END_S))
    envelope = np.zeros(n_samples)
    envelope[burst_mask] = sp_signal.windows.tukey(
        np.count_nonzero(burst_mask),
        alpha=0.5,
    )
    disturbance_c = (12.0 * envelope * np.sin(2.0 * np.pi * 40.0 * t))
    observed_c = clean_c + disturbance_c

    experiments.append({
        "experiment": "C_transient_disturbance",
        "description": (
            "Five-second tapered high-frequency "
            "burst in an otherwise clean signal"
        ),
        "reference": clean_c,
        "observed": observed_c,
        "target_frequencies": [5.0, 10.0, 40.0],
    })

    # --------------------------------------------------------
    # D. LEGITIMATE BETA AND GAMMA OSCILLATIONS
    # --------------------------------------------------------

    clean_d = (
        sinusoid(t, 3.0, 2.0)
        + sinusoid(t, 10.0, 4.0)
        + sinusoid(t, 20.0, 3.0)
        + sinusoid(t, 38.0, 2.5)
    )

    experiments.append({
        "experiment": "D_legitimate_beta_gamma",
        "description": (
            "Disturbance-free signal with target "
            "beta and gamma oscillations"
        ),
        "reference": clean_d,
        "observed": clean_d.copy(),
        "target_frequencies": [3.0, 10.0, 20.0, 38.0],
    })

    # --------------------------------------------------------
    # E. BOUNDARY EFFECTS
    # --------------------------------------------------------

    clean_e = (sinusoid(t, 6.3, 3.0, phase=0.7) + sinusoid(t, 11.7, 5.0, phase=1.2))
    disturbance_e = sinusoid(t, 39.3, 2.0, phase=0.5)
    observed_e = clean_e + disturbance_e

    experiments.append({
        "experiment": "E_boundary_effects",
        "description": (
            "Noninteger frequencies and nonzero phases "
            "for examining edge-related distortion"
        ),
        "reference": clean_e,
        "observed": observed_e,
        "target_frequencies": [6.3, 11.7, 39.3],
    })

    return experiments


# ============================================================
# 5. CONVENTIONAL PREPROCESSING
# ============================================================


def preprocess_channel(channel, fs, config):
    """Apply the existing D3 pipeline to a synthetic channel.

    The public pipeline requires four channels.

    Identical channel copies are supplied solely to satisfy
    that interface. Only the first channel is returned.

    EMD is explicitly disabled here.
    """
    baseline_config = deepcopy(config)
    baseline_config["preprocess"]["emd"]["enabled"] = False
    signal = np.repeat(channel[np.newaxis, :], repeats=4, axis=0)
    cleaned, new_fs = preprocess(signal, fs, baseline_config)

    if new_fs != fs:
        raise ValueError("Unexpected sampling frequency change.")

    if cleaned.shape != signal.shape:
        raise ValueError("Unexpected preprocessing shape change.")

    return cleaned[0].copy()


# ============================================================
# 6. EXPERIMENT-LEVEL VALIDATION
# ============================================================


def _describe_imfs(experiment, imfs, residue, t, fs):
    """Build diagnostic rows for IMFs and residue."""
    name = experiment["experiment"]
    imf_rows = []

    for index, component in enumerate(imfs):

        row = {
            "experiment": name,
            "component_type": "IMF",
            "imf_index": index,
            "component_name": f"IMF_{index + 1}",
            "removed": index in DROP_IMFS,
            "dominant_frequency_hz": dominant_frequency(component, fs),
            "rms": rms(component),
            "sd": float(np.std(component)),
            "peak_to_peak": float(np.ptp(component)),
        }

        for frequency in experiment["target_frequencies"]:

            column = (f"amplitude_at_{frequency:g}_hz")
            row[column] = sinusoidal_amplitude(component, t, frequency)

        imf_rows.append(row)

    imf_rows.append({
        "experiment": name,
        "component_type": "residue",
        "imf_index": np.nan,
        "component_name": "residue",
        "removed": False,
        "dominant_frequency_hz": dominant_frequency(residue, fs),
        "rms": rms(residue),
        "sd": float(np.std(residue)),
        "peak_to_peak": float(np.ptp(residue)),
    })
    return imf_rows


def _compare_band_power(name, reference, baseline, cleaned,
                        fs, bands):
    """Compare reference, baseline and reconstructed band power."""
    f_reference, psd_reference = power_spectrum(reference, fs)
    f_baseline, psd_baseline = power_spectrum(baseline, fs)
    f_cleaned, psd_cleaned = power_spectrum(cleaned, fs)
    band_rows = []

    for band_name, limits in bands.items():

        low_hz, high_hz = limits
        reference_power = band_power(f_reference, psd_reference, low_hz, high_hz)
        baseline_power = band_power(f_baseline, psd_baseline, low_hz, high_hz)
        cleaned_power = band_power(f_cleaned, psd_cleaned, low_hz, high_hz)

        if baseline_power > 0:

            retained_percent = (100.0 * cleaned_power / baseline_power)

        else:

            retained_percent = np.nan

        band_rows.append({
            "experiment": name,
            "band": band_name,
            "low_hz": low_hz,
            "high_hz": high_hz,
            "reference_power": reference_power,
            "baseline_power": baseline_power,
            "cleaned_power": cleaned_power,
            "cleaned_vs_baseline_db": ratio_db(cleaned_power, baseline_power),
            "baseline_vs_reference_db": ratio_db(baseline_power, reference_power),
            "cleaned_vs_reference_db": ratio_db(cleaned_power, reference_power),
            "baseline_power_retained_percent": (retained_percent),
        })
    return band_rows


def _print_experiment_results(summary, imf_rows):
    """Report the validated experiment measurements."""
    print("Samples:", summary["samples"])
    print("Extracted IMFs:", summary["n_imfs"])

    if summary["n_imfs"] > 0:
        print(
            "First IMF dominant frequency:",
            f"{imf_rows[0]['dominant_frequency_hz']:.3f} Hz",
        )

    metrics = [
        ("Full reconstruction maximum error",
         "full_reconstruction_max_error", ".12e", ""),
        ("Reference RMSE before EMD", "before_rmse", ".8f", ""),
        ("Reference RMSE after EMD", "after_rmse", ".8f", ""),
        ("SNR before EMD", "before_snr_db", ".6f", " dB"),
        ("SNR after EMD", "after_snr_db", ".6f", " dB"),
        ("SNR improvement", "snr_improvement_db", ".6f", " dB"),
        ("Removed component RMS", "removed_rms", ".6f", ""),
        ("Reference correlation before",
         "before_reference_correlation", ".8f", ""),
        ("Reference correlation after",
         "after_reference_correlation", ".8f", ""),
        ("Decomposition runtime", "decomposition_time_s", ".6f", " s"),
    ]

    for label, key, precision, unit in metrics:
        print(f"{label}:", f"{summary[key]:{precision}}{unit}")

    print("Scientific outcome:", summary["reference_outcome"])
    print("Software validation:", summary["software_validation"])

    if summary["experiment"] == "C_transient_disturbance":
        print("\nBurst-specific diagnostics:")

        for label, key in [
            ("Inside burst RMSE before", "before_inside_burst_rmse"),
            ("Inside burst RMSE after", "after_inside_burst_rmse"),
            ("Outside burst RMSE before", "before_outside_burst_rmse"),
            ("Outside burst RMSE after", "after_outside_burst_rmse"),
        ]:
            print(f"{label}:", f"{summary[key]:.8f}")

    if summary["experiment"] == "E_boundary_effects":
        print("\nBoundary diagnostics:")

        for label, key in [
            ("Edge RMSE before", "before_edge_rmse"),
            ("Edge RMSE after", "after_edge_rmse"),
            ("Interior RMSE before", "before_interior_rmse"),
            ("Interior RMSE after", "after_interior_rmse"),
            ("Edge/interior RMSE ratio", "edge_to_interior_rmse_ratio"),
        ]:
            print(f"{label}:", f"{summary[key]:.8f}")


def evaluate_experiment(experiment, t, fs, config):
    """Run decomposition, reconstruction and scientific analysis."""
    name = experiment["experiment"]

    print("\n" + "=" * 70)
    print(name)
    print("=" * 70)

    print(experiment["description"])

    reference = preprocess_channel(experiment["reference"], fs, config)
    baseline = preprocess_channel(experiment["observed"], fs, config)
    original_baseline = baseline.copy()
    # --------------------------------------------------------
    # EMD decomposition
    # --------------------------------------------------------
    start = perf_counter()
    imfs, residue = decompose_channel(baseline)
    decomposition_time = perf_counter() - start
    # --------------------------------------------------------
    # Complete reconstruction control
    # --------------------------------------------------------
    full_reconstruction = reconstruct_channel(imfs, residue, [])
    full_error = float(np.max(np.abs(full_reconstruction - baseline)))

    np.testing.assert_allclose(full_reconstruction, baseline, atol=ATOL, rtol=RTOL)

    # --------------------------------------------------------
    # Configured first-IMF removal
    # --------------------------------------------------------

    start = perf_counter()
    cleaned = reconstruct_channel(imfs, residue, DROP_IMFS)
    reconstruction_time = perf_counter() - start

    if imfs.shape[0] > 0:

        expected = baseline - imfs[0]

    else:

        expected = baseline.copy()

    np.testing.assert_allclose(cleaned, expected, atol=ATOL, rtol=RTOL)

    np.testing.assert_array_equal(baseline, original_baseline)

    assert cleaned.shape == baseline.shape
    assert np.isfinite(cleaned).all()

    # --------------------------------------------------------
    # Reference-based scientific measurements
    # --------------------------------------------------------

    before_rmse = rmse(baseline, reference)
    after_rmse = rmse(cleaned, reference)
    before_snr = snr_db(baseline, reference)
    after_snr = snr_db(cleaned, reference)

    if (np.isfinite(before_snr) and np.isfinite(after_snr)):

        snr_improvement = (after_snr - before_snr)

    else:

        snr_improvement = np.nan

    if before_rmse > ATOL:

        rmse_reduction_percent = (100.0 * (1.0 - after_rmse / before_rmse))

    else:

        rmse_reduction_percent = np.nan

    removed = baseline - cleaned

    if after_rmse < before_rmse - ATOL:

        reference_outcome = "IMPROVED"

    elif after_rmse > before_rmse + ATOL:

        reference_outcome = "DEGRADED"

    else:

        reference_outcome = "UNCHANGED"

    # --------------------------------------------------------
    # Boundary and interior measurements
    # --------------------------------------------------------

    edge_mask = ((t < EDGE_DURATION_S) | (t >= DURATION_S - EDGE_DURATION_S))
    interior_mask = ~edge_mask
    before_edge_rmse = rmse(baseline[edge_mask], reference[edge_mask])
    after_edge_rmse = rmse(cleaned[edge_mask], reference[edge_mask])
    before_interior_rmse = rmse(baseline[interior_mask], reference[interior_mask])
    after_interior_rmse = rmse(cleaned[interior_mask], reference[interior_mask])

    if after_interior_rmse > ATOL:

        edge_to_interior_rmse_ratio = (after_edge_rmse / after_interior_rmse)

    else:

        edge_to_interior_rmse_ratio = np.nan

    # --------------------------------------------------------
    # Burst-specific measurements
    # --------------------------------------------------------

    before_inside_burst_rmse = np.nan
    after_inside_burst_rmse = np.nan
    before_outside_burst_rmse = np.nan
    after_outside_burst_rmse = np.nan

    if name == "C_transient_disturbance":

        burst_mask = ((t >= BURST_START_S) & (t < BURST_END_S))
        # A one-second guard interval reduces the influence
        # of conventional filter transients on the outside
        # disturbance measurement.
        outside_mask = ((t < BURST_START_S - 1.0) | (t >= BURST_END_S + 1.0))
        before_inside_burst_rmse = rmse(baseline[burst_mask], reference[burst_mask])
        after_inside_burst_rmse = rmse(cleaned[burst_mask], reference[burst_mask])
        before_outside_burst_rmse = rmse(
            baseline[outside_mask],
            reference[outside_mask],
        )
        after_outside_burst_rmse = rmse(cleaned[outside_mask], reference[outside_mask])

    # --------------------------------------------------------
    # Experiment-level summary
    # --------------------------------------------------------

    summary = {
        "experiment": name,
        "description": experiment["description"],
        "data_type": "synthetic",
        "sampling_frequency_hz": fs,
        "duration_s": len(t) / fs,
        "samples": len(t),
        "n_imfs": imfs.shape[0],
        "first_imf_available": imfs.shape[0] > 0,
        "full_reconstruction_max_error": full_error,
        "reference_rms": rms(reference),
        "baseline_sd": float(np.std(baseline)),
        "cleaned_sd": float(np.std(cleaned)),
        "removed_rms": rms(removed),
        "before_rmse": before_rmse,
        "after_rmse": after_rmse,
        "rmse_reduction_percent": rmse_reduction_percent,
        "before_snr_db": before_snr,
        "after_snr_db": after_snr,
        "snr_improvement_db": snr_improvement,
        "before_reference_correlation": correlation(baseline, reference),
        "after_reference_correlation": correlation(cleaned, reference),
        "before_edge_rmse": before_edge_rmse,
        "after_edge_rmse": after_edge_rmse,
        "before_interior_rmse": before_interior_rmse,
        "after_interior_rmse": after_interior_rmse,
        "edge_to_interior_rmse_ratio": (edge_to_interior_rmse_ratio),
        "before_inside_burst_rmse": (before_inside_burst_rmse),
        "after_inside_burst_rmse": (after_inside_burst_rmse),
        "before_outside_burst_rmse": (before_outside_burst_rmse),
        "after_outside_burst_rmse": (after_outside_burst_rmse),
        "decomposition_time_s": decomposition_time,
        "reconstruction_time_s": reconstruction_time,
        "reference_outcome": reference_outcome,
        "software_validation": "PASS",
    }

    imf_rows = _describe_imfs(experiment, imfs, residue, t, fs)
    band_rows = _compare_band_power(
        name, reference, baseline, cleaned, fs,
        config["features"]["bands"],
    )
    _print_experiment_results(summary, imf_rows)

    return summary, imf_rows, band_rows


# ============================================================
# 7. MAIN VALIDATION WORKFLOW
# ============================================================


def main():
    """Execute all five controlled synthetic experiments."""
    total_start = perf_counter()

    with CONFIG_PATH.open(encoding="utf-8") as file:

        config = yaml.safe_load(file)

    original_config = deepcopy(config)

    if config["preprocess"]["target_fs"] != FS:

        raise ValueError(
            "Synthetic sampling frequency does not "
            "match the project target frequency."
        )

    if config["preprocess"]["emd"]["enabled"] is not False:

        raise ValueError("EMD must remain disabled in default.yaml.")

    if config["preprocess"]["emd"]["drop_imfs"] != DROP_IMFS:

        raise ValueError(
            "Synthetic removal rule does not match "
            "the configured candidate rule."
        )

    t = np.arange(FS * DURATION_S, dtype=np.float64) / FS
    experiments = build_experiments(t, FS)

    print("=" * 70)
    print("D7 CONTROLLED SYNTHETIC EMD VALIDATION")
    print("=" * 70)

    print("Data type: synthetic")
    print("Sampling frequency:", FS)
    print("Duration per experiment:", DURATION_S)
    print("Samples per experiment:", len(t))
    print("Experiments:", len(experiments))
    print("Random seed:", SEED)
    print("IMF removal indices:", DROP_IMFS)
    print("Absolute tolerance:", ATOL)
    print("Relative tolerance:", RTOL)

    print("\nScientific outcomes may be positive, " "negative or unchanged.")

    print("Software correctness does not imply " "physiological artifact removal.")

    summary_rows = []
    all_imf_rows = []
    all_band_rows = []

    for experiment in experiments:

        summary, imf_rows, band_rows = (evaluate_experiment(experiment, t, FS, config))

        summary_rows.append(summary)
        all_imf_rows.extend(imf_rows)
        all_band_rows.extend(band_rows)

    summary_df = pd.DataFrame(summary_rows)
    imf_df = pd.DataFrame(all_imf_rows)
    band_df = pd.DataFrame(all_band_rows)

    # --------------------------------------------------------
    # Final dataset integrity checks
    # --------------------------------------------------------

    assert len(summary_df) == 5

    assert (summary_df["experiment"].nunique() == 5)

    assert len(band_df) == (5 * len(config["features"]["bands"]))

    assert (summary_df["software_validation"] == "PASS").all()

    assert (imf_df["component_type"] == "residue").sum() == 5

    assert not imf_df.loc[imf_df["component_type"] == "residue", "removed"].any()

    required_finite = [
        "full_reconstruction_max_error",
        "before_rmse",
        "after_rmse",
        "baseline_sd",
        "cleaned_sd",
        "removed_rms",
        "decomposition_time_s",
        "reconstruction_time_s",
    ]

    assert np.isfinite(summary_df[required_finite].to_numpy()).all()

    assert config == original_config

    # --------------------------------------------------------
    # Save diagnostic tables
    # --------------------------------------------------------

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    summary_path = (OUTPUT_DIR / "emd_synthetic_summary.csv")
    imf_path = (OUTPUT_DIR / "emd_synthetic_imfs.csv")
    band_path = (OUTPUT_DIR / "emd_synthetic_band_power.csv")

    summary_df.to_csv(summary_path, index=False)

    imf_df.to_csv(imf_path, index=False)

    band_df.to_csv(band_path, index=False)

    # --------------------------------------------------------
    # Final scientific summary
    # --------------------------------------------------------

    print("\n" + "=" * 70)
    print("FINAL SYNTHETIC EXPERIMENT SUMMARY")
    print("=" * 70)

    summary_columns = [
        "experiment",
        "n_imfs",
        "before_rmse",
        "after_rmse",
        "snr_improvement_db",
        "reference_outcome",
    ]

    print(summary_df[summary_columns].to_string(index=False))

    print("\nFIRST IMF CHARACTERISTICS")

    first_imfs = imf_df[
        (imf_df["component_type"] == "IMF")
        & (imf_df["imf_index"] == 0)
    ]

    print(
        first_imfs[
            ["experiment", "dominant_frequency_hz", "rms"]
        ].to_string(index=False)
    )

    print("\nLEGITIMATE BETA/GAMMA PRESERVATION")

    legitimate_bands = band_df[
        (band_df["experiment"] == "D_legitimate_beta_gamma")
        & band_df["band"].isin(["beta", "gamma"])
    ]

    print(
        legitimate_bands[
            [
                "band",
                "baseline_power",
                "cleaned_power",
                "baseline_power_retained_percent",
                "cleaned_vs_baseline_db",
            ]
        ].to_string(index=False)
    )

    print("\nSOFTWARE VALIDATION")

    print(
        "Maximum full reconstruction error:",
        f"{summary_df['full_reconstruction_max_error'].max():.12e}",
    )

    print(
        "Total decomposition time:",
        f"{summary_df['decomposition_time_s'].sum():.6f} s",
    )

    print(
        "Total reconstruction time:",
        f"{summary_df['reconstruction_time_s'].sum():.6f} s",
    )

    print("\nGENERATED FILES")

    print(f"{summary_path.relative_to(PROJECT_ROOT)}: " f"{len(summary_df)} rows")

    print(f"{imf_path.relative_to(PROJECT_ROOT)}: " f"{len(imf_df)} rows")

    print(f"{band_path.relative_to(PROJECT_ROOT)}: " f"{len(band_df)} rows")

    elapsed = perf_counter() - total_start

    print("\nTotal validation runtime:", f"{elapsed:.6f} s")

    print("\n" + "=" * 70)
    print("D7 SYNTHETIC SOFTWARE VALIDATION: PASS")
    print("=" * 70)

    print("Scientific effectiveness must be evaluated " "from the reported metrics.")

    print("These results do not demonstrate physiological " "EEG artifact removal.")


if __name__ == "__main__":
    main()
