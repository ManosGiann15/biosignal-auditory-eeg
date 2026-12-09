
"""Tests for D2 dataset preparation and EEG loading."""

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from src.data.download import (
    read_checksums,
    verify_checksum,
    convert_to_parquet
)

from src.data.loader import (
    CHANNELS,
    parse_filename,
    list_recordings,
    load_signal
)


ROOT = Path(__file__).resolve().parents[1]

RAW_DIR = ROOT / "data" / "raw"
PARQUET_DIR = ROOT / "data" / "parquet"


# ==================================================
# 1. Test filename parsing
# ==================================================

def test_parse_rest_filename():

    result = parse_filename(
        "s03_ex01_s02.csv"
    )

    assert result == (3, 1, 2)


def test_parse_auditory_filename():

    result = parse_filename(
        "s03_ex05.parquet"
    )

    assert result == (3, 5, 0)


def test_invalid_filename():

    with pytest.raises(ValueError):

        parse_filename("invalid.csv")


# ==================================================
# 2. Test the complete recording inventory
# ==================================================

def test_recording_inventory():

    recordings = list_recordings(PARQUET_DIR)

    assert recordings.shape == (240, 4)

    assert recordings.columns.tolist() == [
        "subject",
        "experiment",
        "session",
        "path"
    ]

    assert set(recordings["subject"]) == set(
        range(1, 21)
    )

    assert not recordings.duplicated([
        "subject",
        "experiment",
        "session"
    ]).any()

    expected_recordings = {
        (experiment, session)
        for experiment in [1, 2]
        for session in [1, 2, 3]
    }

    expected_recordings.update({
        (experiment, 0)
        for experiment in range(5, 11)
    })

    for subject, group in recordings.groupby("subject"):

        actual_recordings = set(
            zip(
                group["experiment"],
                group["session"]
            )
        )

        assert len(group) == 12

        assert actual_recordings == expected_recordings


# ==================================================
# 3. Test original CSV checksums
# ==================================================

def test_original_checksums():

    checksums = read_checksums(
        RAW_DIR / "SHA256SUMS.txt"
    )

    required = [
        path
        for path in checksums
        if path.startswith("Segmented_Data/")
        and path.endswith(".csv")
    ]

    assert len(required) == 240

    required.append("Subjects.csv")

    for relative_path in required:

        assert verify_checksum(
            RAW_DIR / relative_path,
            checksums[relative_path]
        ), f"Checksum failed: {relative_path}"


# ==================================================
# 4. Test CSV-to-Parquet conversion
# ==================================================

def test_conversion(tmp_path):

    original = pd.DataFrame({
        "Unnamed: 0": [13200, 13201, 13202],
        "T7": [1.25, 2.50, 3.75],
        "F8": [4.25, 5.50, 6.75],
        "Cz": [7.25, 8.50, 9.75],
        "P4": [10.25, 11.50, 12.75]
    })

    csv_path = tmp_path / "example.csv"
    parquet_path = tmp_path / "example.parquet"

    original.to_csv(
        csv_path,
        index=False
    )

    convert_to_parquet(
        csv_path,
        parquet_path
    )

    converted = pd.read_parquet(
        parquet_path
    )

    pd.testing.assert_frame_equal(
        original,
        converted,
        check_exact=True
    )


# ==================================================
# 5. Test canonical channel order
# ==================================================

def test_channel_order(tmp_path):

    # Deliberately reverse the channel order.
    df = pd.DataFrame({
        "P4": [4.0, 4.1],
        "Cz": [3.0, 3.1],
        "F8": [2.0, 2.1],
        "T7": [1.0, 1.1]
    })

    path = tmp_path / "reversed.parquet"

    df.to_parquet(
        path,
        index=False
    )

    signal = load_signal(path)

    expected = np.array([
        [1.0, 1.1],
        [2.0, 2.1],
        [3.0, 3.1],
        [4.0, 4.1]
    ])

    np.testing.assert_array_equal(
        signal,
        expected
    )


# ==================================================
# 6. Test all real EEG signals
# ==================================================

def test_signal_shapes():

    recordings = list_recordings(PARQUET_DIR)

    assert len(recordings) == 240

    for path in recordings["path"]:

        signal = load_signal(path)

        assert signal.ndim == 2

        assert signal.shape[0] == 4

        assert signal.shape[1] > 0

        assert np.issubdtype(
            signal.dtype,
            np.number
        )


# ==================================================
# 7. Verify real CSV and Parquet equality
# ==================================================

def test_csv_parquet_equality():

    recordings = list_recordings(PARQUET_DIR)

    for path in recordings["path"]:

        parquet_path = Path(path)

        csv_path = (
            RAW_DIR
            / "Segmented_Data"
            / parquet_path.with_suffix(".csv").name
        )

        # original_table = pd.read_csv(
        #     csv_path,
        #     float_precision="round_trip"
        # )

        original_table = pd.read_csv(csv_path)

        converted_table = pd.read_parquet(
            parquet_path
        )

        pd.testing.assert_frame_equal(
            original_table,
            converted_table,
            check_exact=True
        )

        original_signal = load_signal(csv_path)

        converted_signal = load_signal(parquet_path)

        np.testing.assert_array_equal(
            original_signal,
            converted_signal
        )
