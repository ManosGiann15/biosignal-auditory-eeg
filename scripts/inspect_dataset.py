
"""Inspect the EEG dataset and generate diagnostic statistics."""

from pathlib import Path
import argparse

import numpy as np
import pandas as pd

from src.data.loader import (
    list_recordings,
    load_signal,
    CHANNELS,
)


ROOT = Path(__file__).resolve().parents[1]

RAW_DIR = ROOT / "data" / "raw" / "Segmented_Data"
PARQUET_DIR = ROOT / "data" / "parquet" / "Segmented_Data"
OUTPUT_DIR = ROOT / "results" / "diagnostics"

FS = 200


def directory_size(directory, extension):
    """Calculate the total size of files with a given extension."""

    return sum(
        path.stat().st_size
        for path in directory.glob(f"*.{extension}")
    )


def inspect_storage():
    """Compare original CSV and Parquet storage requirements."""

    csv_size = directory_size(RAW_DIR, "csv")
    parquet_size = directory_size(PARQUET_DIR, "parquet")

    mib = 1024 ** 2

    print("\n" + "=" * 60)
    print("DATASET STORAGE")
    print("=" * 60)

    print(f"CSV storage:     {csv_size / mib:.2f} MiB")
    print(f"Parquet storage: {parquet_size / mib:.2f} MiB")

    if csv_size > 0 and parquet_size > 0:

        saved = csv_size - parquet_size

        reduction = 100 * saved / csv_size

        ratio = csv_size / parquet_size

        print(f"Storage saved:   {saved / mib:.2f} MiB")
        print(f"Size reduction:  {reduction:.2f}%")
        print(f"Compression ratio: {ratio:.2f}x")


def inspect_dataset():
    """Inspect every recording and collect dataset diagnostics."""

    recordings = list_recordings(PARQUET_DIR)

    rows = []

    for row in recordings.itertuples(index=False):

        signal = load_signal(row.path)

        rows.append({
            "recording": Path(row.path).stem,
            "subject": row.subject,
            "experiment": row.experiment,
            "session": row.session,
            "channels": signal.shape[0],
            "samples": signal.shape[1],
            "duration_s": signal.shape[1] / FS,
            "nan_values": int(np.isnan(signal).sum()),
            "infinite_values": int(np.isinf(signal).sum()),
        })

    inventory = pd.DataFrame(rows)

    total_samples = inventory["samples"].sum()

    total_measurements = (
        inventory["samples"] * inventory["channels"]
    ).sum()

    total_duration = inventory["duration_s"].sum()

    invalid = inventory[
        (inventory["nan_values"] > 0)
        | (inventory["infinite_values"] > 0)
        | (inventory["channels"] != 4)
    ]

    print("\n" + "=" * 60)
    print("DATASET INVENTORY")
    print("=" * 60)

    print("Total recordings:", len(inventory))
    print("Unique subjects:", inventory["subject"].nunique())
    print("Total time samples:", total_samples)
    print("Total EEG measurements:", total_measurements)

    print(f"Total duration: {total_duration / 3600:.4f} hours")

    print("Total NaN values:", inventory["nan_values"].sum())

    print(
        "Total infinite values:",
        inventory["infinite_values"].sum()
    )

    print("Problematic recordings:", len(invalid))

    print("\nRECORDINGS PER SUBJECT")

    print(
        inventory.groupby("subject").size().to_string()
    )

    print("\nRECORDINGS PER EXPERIMENT")

    print(
        inventory.groupby("experiment").size().to_string()
    )

    print("\nRECORDING DURATION STATISTICS")

    print(
        inventory["duration_s"].describe().to_string()
    )

    exceptions = inventory[
        inventory["samples"] != 120 * FS
    ]

    print("\nRECORDINGS NOT EXACTLY 120 SECONDS")

    print(
        exceptions[
            ["recording", "samples", "duration_s"]
        ].to_string(index=False)
    )

    output_path = OUTPUT_DIR / "recording_inventory.csv"

    inventory.to_csv(output_path, index=False)

    print("\nInventory saved to:", output_path)

    return inventory


def inspect_recording(recording):
    """Calculate descriptive statistics for a selected recording."""

    path = PARQUET_DIR / f"{recording}.parquet"

    signal = load_signal(path)

    table = pd.DataFrame(
        signal.T,
        columns=CHANNELS,
    )

    statistics = table.describe().T

    statistics["median"] = table.median()

    statistics["range"] = (
        table.max() - table.min()
    )

    print("\n" + "=" * 60)
    print("INDIVIDUAL RECORDING")
    print("=" * 60)

    print("Recording:", recording)
    print("Signal shape:", signal.shape)
    print("Sampling frequency:", FS)
    print("Duration:", signal.shape[1] / FS)

    print("\nCHANNEL STATISTICS")

    print(statistics.to_string())

    output_path = OUTPUT_DIR / f"{recording}_raw_statistics.csv"

    statistics.to_csv(
        output_path,
        index_label="channel",
    )

    print("\nStatistics saved to:", output_path)


def main():

    parser = argparse.ArgumentParser(
        description="Inspect the original EEG dataset."
    )

    parser.add_argument(
        "--recording",
        default="s01_ex05",
        help="Recording filename without its extension.",
    )

    args = parser.parse_args()

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    inspect_storage()

    inspect_dataset()

    inspect_recording(args.recording)


if __name__ == "__main__":
    main()
