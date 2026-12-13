"""F7: the full feature table (all families of F2-F6) on real data.

    python -m src.features.build

Each recording is preprocessed (D3) and windowed (D4) once, and every
feature family is computed on those same windows.
"""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from src.features.spectral import (
    SAMPLING_FREQUENCY,
    FREQUENCY_BANDS,
    METADATA_COLUMNS,
    PROJECT_ROOT,
    CONFIG_PATH,
    load_config,
    iterate_windows,
    bandpower_row,
)
from src.features.spectral_ratios import ratio_entropy_row
from src.features.hjorth import hjorth_row
from src.features.connectivity import extract_connectivity_features
from src.features.wpli import extract_wpli_features

from src.data.loader import list_recordings, load_signal


# Number of columns per family in the feature dictionary (docs/features.md)
EXPECTED_COLUMNS = {
    "abspower": 20,
    "relpower": 20,
    "ratio": 12,
    "entropy": 4,
    "hjorth": 12,
    "stats": 12,
    "coh": 30,
    "plv": 30,
    "wpli": 30,
}

# Families whose values must lie between 0 and 1
BETWEEN_0_AND_1 = ("relpower", "entropy", "coh", "plv", "wpli")

N_RECORDINGS = 240


# ==================================================
# 1. Build the table
# ==================================================

def build_table(recordings, config):
    """One row per window with the identifiers and all features."""

    bands = {
        name: tuple(float(x) for x in limits)
        for name, limits in config["features"]["bands"].items()
    }

    if bands != FREQUENCY_BANDS:
        raise ValueError("Bands in the config differ from F2/F3.")

    rows = []

    for row, window, fs in iterate_windows(recordings, config):
        row.update(bandpower_row(window, fs))
        row.update(ratio_entropy_row(window, fs))
        row.update(hjorth_row(window))
        row.update(extract_connectivity_features(window, fs, config))
        row.update(extract_wpli_features(window, fs, config))
        rows.append(row)

    return pd.DataFrame(rows)


# ==================================================
# 2. Check the table
# ==================================================

def expected_windows(recordings, config):
    """Windows per recording, calculated from the raw length alone."""

    fs = config["preprocess"]["target_fs"]
    size = int(round(config["window"]["length_s"] * fs))
    step = int(round(size * (1 - config["window"]["overlap"])))
    cap = int(config["preprocess"]["max_duration_s"] * fs)

    counts = {}

    for _, recording in recordings.iterrows():

        n_samples = load_signal(recording["path"]).shape[1]
        n_samples = int(np.ceil(n_samples * fs / SAMPLING_FREQUENCY))
        n_samples = min(n_samples, cap)

        key = (
            recording["subject"],
            recording["experiment"],
            recording["session"],
        )
        counts[key] = max((n_samples - size) // step + 1, 0)

    return counts


def check_table(table, recordings, config):
    """Return a list of problems. An empty list means the table is sound."""

    problems = []

    features = table.drop(columns=METADATA_COLUMNS)
    family = features.columns.str.split("__").str[0]

    counts = family.value_counts().to_dict()

    if counts != EXPECTED_COLUMNS:
        problems.append(f"Wrong columns per family: {counts}")

    rows = table.groupby(["subject", "experiment", "session"]).size()

    for key, expected in expected_windows(recordings, config).items():
        found = rows.get(key, 0)

        if found != expected:
            problems.append(
                f"Recording {key}: {found} windows, expected {expected}"
            )

    values = features.to_numpy(dtype=np.float64)

    if not np.isfinite(values).all():
        problems.append("The table contains NaN or infinity.")

    for column in features.columns:
        name = column.split("__")[0]
        low, high = features[column].min(), features[column].max()

        if name in BETWEEN_0_AND_1 and (low < 0 or high > 1 + 1e-9):
            problems.append(f"{column} is outside 0-1.")

        if name in ("ratio", "hjorth") and low < 0:
            problems.append(f"{column} is negative.")

        if low == high:
            problems.append(f"{column} is constant.")

    return problems


def family_ranges(table):
    """Smallest and largest value of each family."""

    ranges = {}

    for family in EXPECTED_COLUMNS:
        values = table.filter(regex=f"^{family}__").to_numpy()
        ranges[family] = {"min": values.min(), "max": values.max()}

    return pd.DataFrame(ranges).T


# ==================================================
# 3. Run
# ==================================================

def recordings_directory(config):
    """Find Segmented_Data inside the raw data folder of the config."""

    raw = PROJECT_ROOT / config["paths"]["raw"]
    found = sorted(raw.rglob("Segmented_Data"))

    if not found:
        raise FileNotFoundError(f"No Segmented_Data folder inside {raw}")

    return found[0]


def table_path(config):
    """File name of INTERFACES B3, e.g. features_w4_o50_emdoff.parquet."""

    length = config["window"]["length_s"]
    overlap = config["window"]["overlap"]
    emd = "on" if config["preprocess"]["emd"]["enabled"] else "off"

    name = f"features_w{length:g}_o{overlap * 100:.0f}_emd{emd}.parquet"

    return PROJECT_ROOT / config["paths"]["processed"] / name


def build_features(config):
    """Build, check and save the feature table (INTERFACES B3)."""

    recordings = list_recordings(recordings_directory(config))

    if len(recordings) != N_RECORDINGS:
        raise ValueError(
            f"Found {len(recordings)} recordings, expected {N_RECORDINGS}."
        )

    print(f"Recordings loaded: {len(recordings)}")
    print("Calculating all features (this takes several minutes)...")

    table = build_table(recordings, config)
    problems = check_table(table, recordings, config)

    if problems:
        raise ValueError(
            "The table was not saved:\n" + "\n".join(problems[:20])
        )

    path = table_path(config)
    path.parent.mkdir(parents=True, exist_ok=True)
    table.to_parquet(path, index=False)

    print("\nF7 COMPLETED")
    print(f"Rows: {len(table)}")
    print(f"Feature columns: {len(table.columns) - len(METADATA_COLUMNS)}")
    print("All checks passed.")
    print(f"Saved to: {path}")
    print("\nRange per family:")
    print(family_ranges(table).round(3).to_string())

    return table


def main():
    parser = argparse.ArgumentParser(description="Build the feature table.")
    parser.add_argument("--config", default=CONFIG_PATH, type=Path)

    build_features(load_config(parser.parse_args().config))


if __name__ == "__main__":
    main()
