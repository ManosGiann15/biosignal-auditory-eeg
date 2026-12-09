
"""Validate D4 duration truncation and windowing on all EEG recordings."""

from pathlib import Path

import numpy as np
import pandas as pd
import yaml

from src.data.loader import list_recordings, load_signal
from src.preprocess.pipeline import preprocess
from src.preprocess.windowing import (
    truncate_signal,
    window_recording,
)


ROOT = Path(__file__).resolve().parents[1]
CONFIG_PATH = ROOT / "configs" / "default.yaml"


def validate_recording(record, config):
    """Validate windowing for one real EEG recording."""

    signal = load_signal(record.path)

    raw_fs = 200

    cleaned, fs = preprocess(
        signal,
        raw_fs,
        config
    )

    truncated = truncate_signal(
        cleaned,
        fs,
        config["preprocess"]["max_duration_s"]
    )

    windows = window_recording(
        cleaned,
        fs,
        config
    )

    window_size = int(round(
        config["window"]["length_s"] * fs
    ))

    hop_size = int(round(
        window_size *
        (1 - config["window"]["overlap"])
    ))

    n_samples = truncated.shape[1]

    expected_windows = max(
        0,
        1 + (n_samples - window_size) // hop_size
    )

    expected_shape = (
        expected_windows,
        4,
        window_size
    )

    if windows.shape != expected_shape:
        raise ValueError(
            f"Expected {expected_shape}, "
            f"received {windows.shape}."
        )

    if not np.isfinite(windows).all():
        raise ValueError(
            "Window array contains non-finite values."
        )

    max_samples = int(np.floor(
        config["preprocess"]["max_duration_s"] * fs
    ))

    expected_retained = min(
        cleaned.shape[1],
        max_samples
    )

    if n_samples != expected_retained:
        raise ValueError(
            "Incorrect number of retained samples."
        )

    if expected_windows > 0:

        # Verify the exact contents of every window.
        for index, window in enumerate(windows):

            start = index * hop_size

            expected = truncated[
                :,
                start:start + window_size
            ]

            if not np.array_equal(window, expected):
                raise ValueError(
                    f"Incorrect window contents at index {index}."
                )

        covered_samples = (
            (expected_windows - 1) * hop_size
            + window_size
        )

    else:
        covered_samples = 0

    return {
        "recording": Path(record.path).stem,
        "subject": record.subject,
        "experiment": record.experiment,
        "session": record.session,
        "status": "PASS",
        "raw_samples": signal.shape[1],
        "preprocessed_samples": cleaned.shape[1],
        "retained_samples": n_samples,
        "discarded_samples": (
            cleaned.shape[1] - n_samples
        ),
        "original_duration_s": (
            signal.shape[1] / raw_fs
        ),
        "retained_duration_s": n_samples / fs,
        "duration_capped": (
            cleaned.shape[1] > n_samples
        ),
        "sampling_frequency": fs,
        "channels": windows.shape[1],
        "samples_per_window": window_size,
        "stride_samples": hop_size,
        "expected_windows": expected_windows,
        "actual_windows": windows.shape[0],
        "unused_tail_samples": (
            n_samples - covered_samples
        ),
        "nan_values": int(np.isnan(windows).sum()),
        "infinite_values": int(np.isinf(windows).sum()),
        "error": ""
    }


def validate_dataset(config):
    """Validate all recordings and save diagnostic results."""

    raw_dir = ROOT / config["paths"]["raw"]

    parquet_dir = (
        raw_dir.parent / "parquet" / "Segmented_Data"
    )

    if parquet_dir.is_dir():
        dataset_dir = parquet_dir
    else:
        dataset_dir = raw_dir / "Segmented_Data"

    recordings = list_recordings(dataset_dir)

    results = []

    print("=" * 60)
    print("D4: EEG WINDOWING VALIDATION")
    print("=" * 60)

    print("Dataset:", dataset_dir)
    print("Recordings:", len(recordings))

    print(
        "Duration cap:",
        config["preprocess"]["max_duration_s"],
        "seconds"
    )

    print(
        "Window length:",
        config["window"]["length_s"],
        "seconds"
    )

    print(
        "Overlap:",
        config["window"]["overlap"] * 100,
        "%"
    )

    for index, record in enumerate(
        recordings.itertuples(index=False),
        start=1
    ):

        try:
            result = validate_recording(
                record,
                config
            )

        except Exception as error:

            result = {
                "recording": Path(record.path).stem,
                "subject": record.subject,
                "experiment": record.experiment,
                "session": record.session,
                "status": "FAIL",
                "error": str(error)
            }

        results.append(result)

        if index % 20 == 0 or index == len(recordings):

            print(
                f"Validated {index}/{len(recordings)} recordings"
            )

    table = pd.DataFrame(results)

    output_dir = (
        ROOT /
        config["paths"]["results"] /
        "diagnostics"
    )

    output_dir.mkdir(
        parents=True,
        exist_ok=True
    )

    output_path = output_dir / "windowing_validation.csv"

    table.to_csv(
        output_path,
        index=False
    )

    passed = table[table["status"] == "PASS"]
    failed = table[table["status"] == "FAIL"]

    print("\n" + "=" * 60)
    print("VALIDATION SUMMARY")
    print("=" * 60)

    print("Total recordings:", len(table))
    print("Passed:", len(passed))
    print("Failed:", len(failed))

    if not passed.empty:

        print(
            "Total complete windows:",
            int(passed["actual_windows"].sum())
        )

        print(
            "Duration-capped recordings:",
            int(passed["duration_capped"].sum())
        )

        print(
            "Discarded time samples:",
            int(passed["discarded_samples"].sum())
        )

        print(
            "Unused tail samples:",
            int(passed["unused_tail_samples"].sum())
        )

        print(
            "Recordings without complete windows:",
            int((passed["actual_windows"] == 0).sum())
        )

        print(
            "NaN values:",
            int(passed["nan_values"].sum())
        )

        print(
            "Infinite values:",
            int(passed["infinite_values"].sum())
        )

        print("\nWindow-count distribution:")

        print(
            passed["actual_windows"]
            .value_counts()
            .sort_index()
            .to_string()
        )

        print("\nNon-standard recording durations:")

        unusual = passed[
            passed["original_duration_s"] !=
            config["preprocess"]["max_duration_s"]
        ]

        print(
            unusual[
                [
                    "recording",
                    "original_duration_s",
                    "retained_duration_s",
                    "actual_windows"
                ]
            ].to_string(index=False)
        )

        print("\nWindows by experiment:")

        print(
            passed.groupby("experiment")["actual_windows"]
            .sum()
            .to_string()
        )

    print("\nOutput:", output_path)

    if not failed.empty:

        print("\nFailed recordings:")

        print(
            failed[
                ["recording", "error"]
            ].to_string(index=False)
        )

        raise RuntimeError(
            "One or more recordings failed validation."
        )

    if len(table) != 240:
        raise RuntimeError(
            f"Expected 240 recordings, found {len(table)}."
        )

    print("\nD4 dataset validation completed successfully.")

    return table


def main():

    with CONFIG_PATH.open() as file:
        config = yaml.safe_load(file)

    validate_dataset(config)


if __name__ == "__main__":
    main()
