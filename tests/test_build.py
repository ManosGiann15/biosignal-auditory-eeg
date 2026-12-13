"""Tests for F7: the full feature table."""

import numpy as np
import pandas as pd
import pytest

from src.data.loader import list_recordings
from src.features.build import (
    EXPECTED_COLUMNS,
    build_table,
    check_table,
    table_path,
)
from src.features.spectral import METADATA_COLUMNS, load_config


@pytest.fixture(scope="module")
def built(tmp_path_factory):
    """Two small synthetic recordings through the whole chain."""
    config = load_config()
    folder = tmp_path_factory.mktemp("recordings")
    rng = np.random.default_rng(0)

    for name, seconds in (("s01_ex01_s01", 20), ("s01_ex05", 130)):
        pd.DataFrame(
            rng.standard_normal((seconds * 200, 4)) * 20,
            columns=["T7", "F8", "Cz", "P4"],
        ).to_parquet(folder / f"{name}.parquet")

    recordings = list_recordings(folder)

    return build_table(recordings, config), recordings, config


def test_shape_and_checks(built):
    table, recordings, config = built

    # 20 s gives 9 windows; 130 s is capped to 120 s and gives 59
    assert len(table) == 9 + 59
    assert len(table.columns) == 5 + 170
    assert sum(EXPECTED_COLUMNS.values()) == 170
    assert check_table(table, recordings, config) == []


def test_column_names_follow_the_interface(built):
    table = built[0]

    assert list(table.columns[:5]) == METADATA_COLUMNS
    for column in (
        "abspower__T7__alpha",
        "ratio__F8__theta_beta",
        "entropy__Cz__spectral",
        "hjorth__P4__mobility",
        "stats__T7__skew",
        "coh__T7-F8__delta",
        "plv__Cz-P4__gamma",
        "wpli__T7-P4__beta",
    ):
        assert column in table.columns
    assert all(len(c.split("__")) == 3 for c in table.columns[5:])


def test_problems_are_reported(built):
    table, recordings, config = built

    broken = table.iloc[1:].copy()
    broken.iloc[0, 10] = np.nan

    problems = " ".join(check_table(broken, recordings, config))

    assert "NaN" in problems
    assert "windows, expected" in problems


def test_file_name():
    assert table_path(load_config()).name == "features_w4_o50_emdoff.parquet"
