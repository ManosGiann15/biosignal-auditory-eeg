
"""Validate the EEG preprocessing pipeline on real recordings."""

from pathlib import Path
import argparse

import numpy as np
import pandas as pd
import yaml

from src.data.loader import (
    list_recordings,
    load_signal,
    CHANNELS,
)

from src.preprocess.pipeline import preprocess


ROOT = Path(__file__).resolve().parents[1]

CONFIG_PATH = ROOT / "configs" / "default.yaml"

PARQUET_DIR = ROOT / "data" / "parquet" / "Segmented_Data"

FS = 200


def percentage_reduction(before, after):
    """Calculate percentage reduction safely."""

    if before == 0:
        return np.nan

    return 100 * (1 - after / before)


def validate_recording(recording, config, output_dir):
    """Preprocess one recording and compare channel statistics."""

    path = PARQUET_DIR / f"{recording}.parquet"

    raw = load_signal(path)

    cleaned, fs = preprocess(raw, FS, config)

    print("\n" + "=" * 60)
    print("D3 - REAL EEG PREPROCESSING VALIDATION")
    print("=" * 60)

    print("Recording:", path.name)
    print("Original shape:", raw.shape)
    print("Cleaned shape:", cleaned.shape)
    print("Sampling frequency:", fs)
    print("Duration:", cleaned.shape[1] / fs, "seconds")
    print("Finite values:", np.isfinite(cleaned).all())

    rows = []

    for i, channel in enumerate(CHANNELS):

        raw_channel = raw[i]
        clean_channel = cleaned[i]

        raw_mean = raw_channel.mean()
        clean_mean = clean_channel.mean()

        raw_std = raw_channel.std()
        clean_std = clean_channel.std()

        raw_range = np.ptp(raw_channel)
        clean_range = np.ptp(clean_channel)

        rows.append({
            "recording": recording,
            "channel": channel,
            "raw_mean": raw_mean,
            "cleaned_mean": clean_mean,
            "offset_reduction_pct": percentage_reduction(
                abs(raw_mean),
                abs(clean_mean),
            ),
            "raw_std": raw_std,
            "cleaned_std": clean_std,
            "std_reduction_pct": percentage_reduction(
                raw_std,
                clean_std,
            ),
            "raw_min": raw_channel.min(),
            "cleaned_min": clean_channel.min(),
            "raw_max": raw_channel.max(),
            "cleaned_max": clean_channel.max(),
            "raw_range": raw_range,
            "cleaned_range": clean_range,
            "range_reduction_pct": percentage_reduction(
                raw_range,
                clean_range,
            ),
        })

    statistics = pd.DataFrame(rows)

    print("\nCHANNEL STATISTICS")

    for row in statistics.itertuples(index=False):

        print("\n" + "-" * 40)
        print("Channel:", row.channel)

        print(f"Raw mean:       {row.raw_mean:.6f}")
        print(f"Cleaned mean:   {row.cleaned_mean:.6f}")

        print(f"Raw std:        {row.raw_std:.6f}")
        print(f"Cleaned std:    {row.cleaned_std:.6f}")

        print(f"Raw minimum:    {row.raw_min:.6f}")
        print(f"Cleaned minimum:{row.cleaned_min:.6f}")

        print(f"Raw maximum:    {row.raw_max:.6f}")
        print(f"Cleaned maximum:{row.cleaned_max:.6f}")

        print(f"Raw range:      {row.raw_range:.6f}")
        print(f"Cleaned range:  {row.cleaned_range:.6f}")

        print(
            f"SD reduction:   {row.std_reduction_pct:.2f}%"
        )

        print(
            f"Range reduction:{row.range_reduction_pct:.2f}%"
        )

    if raw.shape != cleaned.shape:
        raise ValueError("Unexpected change in signal dimensions.")

    if fs != FS:
        raise ValueError("Unexpected sampling frequency.")

    if not np.isfinite(cleaned).all():
        raise ValueError("Invalid values in preprocessed signal.")

    output_path = (
        output_dir / f"{recording}_preprocessing_statistics.csv"
    )

    statistics.to_csv(output_path, index=False)

    print("\nStatistics saved to:", output_path)

    print("\n" + "=" * 60)
    print("REAL EEG VALIDATION PASSED")
    print("=" * 60)


def validate_dataset(config, output_dir):
    """Validate preprocessing across all EEG recordings."""

    recordings = list_recordings(PARQUET_DIR)

    rows = []

    print("\n" + "=" * 60)
    print("FULL DATASET PREPROCESSING VALIDATION")
    print("=" * 60)

    for index, row in enumerate(
        recordings.itertuples(index=False),
        start=1,
    ):

        recording = Path(row.path).stem

        result = {
            "recording": recording,
            "subject": row.subject,
            "experiment": row.experiment,
            "session": row.session,
            "status": "FAILED",
            "raw_samples": None,
            "cleaned_samples": None,
            "channels": None,
            "sampling_frequency": None,
            "nan_values": None,
            "infinite_values": None,
            "error": "",
        }

        try:

            raw = load_signal(row.path)

            cleaned, fs = preprocess(raw, FS, config)

            result.update({
                "raw_samples": raw.shape[1],
                "cleaned_samples": cleaned.shape[1],
                "channels": cleaned.shape[0],
                "sampling_frequency": fs,
                "nan_values": int(np.isnan(cleaned).sum()),
                "infinite_values": int(np.isinf(cleaned).sum()),
            })

            if cleaned.shape != raw.shape:
                raise ValueError("Signal shape changed.")

            if cleaned.shape[0] != 4:
                raise ValueError("Incorrect channel count.")

            if fs != FS:
                raise ValueError("Incorrect sampling frequency.")

            if not np.isfinite(cleaned).all():
                raise ValueError("Non-finite output values.")

            result["status"] = "PASSED"

        except Exception as error:

            result["error"] = str(error)

        rows.append(result)

        if index % 20 == 0 or index == len(recordings):

            print(
                f"Processed {index}/{len(recordings)} recordings"
            )

    validation = pd.DataFrame(rows)

    passed = validation[
        validation["status"] == "PASSED"
    ]

    failed = validation[
        validation["status"] == "FAILED"
    ]

    total_samples = int(
        passed["cleaned_samples"].sum()
    )

    print("\nVALIDATION SUMMARY")

    print("Total recordings:", len(validation))
    print("Successfully preprocessed:", len(passed))
    print("Failed recordings:", len(failed))
    print("Total time samples:", total_samples)
    print("Total EEG measurements:", total_samples * 4)

    print(
        "Total duration:",
        round(total_samples / FS / 3600, 4),
        "hours",
    )

    output_path = output_dir / "preprocessing_validation.csv"

    validation.to_csv(output_path, index=False)

    print("\nValidation results saved to:", output_path)

    if not failed.empty:

        print("\nFAILED RECORDINGS")

        print(
            failed[
                ["recording", "error"]
            ].to_string(index=False)
        )

        raise RuntimeError("Dataset preprocessing validation failed.")

    if len(validation) != 240:
        raise RuntimeError("Expected exactly 240 recordings.")

    print("\n" + "=" * 60)
    print("FULL DATASET VALIDATION PASSED")
    print("=" * 60)


def main():

    parser = argparse.ArgumentParser(
        description="Validate EEG preprocessing."
    )

    parser.add_argument(
        "--recording",
        default="s01_ex05",
        help="Recording filename without its extension.",
    )

    parser.add_argument(
        "--all",
        action="store_true",
        help="Also validate all 240 EEG recordings.",
    )

    args = parser.parse_args()

    with open(CONFIG_PATH) as file:
        config = yaml.safe_load(file)

    output_dir = (
        ROOT / config["paths"]["results"] / "diagnostics"
    )

    output_dir.mkdir(parents=True, exist_ok=True)

    validate_recording(
        args.recording,
        config,
        output_dir,
    )

    if args.all:
        validate_dataset(config, output_dir)


if __name__ == "__main__":
    main()
