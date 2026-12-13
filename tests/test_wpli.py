"""Tests for F6: weighted phase-lag index."""

import numpy as np
import pandas as pd
import pytest

from src.features.connectivity import extract_connectivity_features
from src.features.spectral import SAMPLING_FREQUENCY, load_config
from src.features.wpli import build_feature_table, extract_wpli_features

FS = SAMPLING_FREQUENCY
T = np.arange(4 * FS) / FS


@pytest.fixture
def config():
    return load_config()


def mean_values(lag, config, runs=50):
    """Mean wPLI and PLV of a 10 Hz pair with independent noise."""
    rng = np.random.default_rng(0)
    wpli, plv = [], []

    for _ in range(runs):
        a = np.sin(2 * np.pi * 10 * T)
        b = np.sin(2 * np.pi * 10 * T + lag)
        window = np.stack([a, b, a, b]) + 0.2 * rng.standard_normal((4, len(T)))

        wpli.append(
            extract_wpli_features(window, FS, config)["wpli__T7-F8__alpha"]
        )
        plv.append(
            extract_connectivity_features(window, FS, config)["plv__T7-F8__alpha"]
        )

    return np.mean(wpli), np.mean(plv)


def test_zero_lag_is_low_but_plv_is_high(config):
    wpli, plv = mean_values(0.0, config)

    assert wpli < 0.5
    assert plv > 0.9


def test_90_degree_lag_is_close_to_one(config):
    wpli, plv = mean_values(np.pi / 2, config)

    assert wpli > 0.95
    assert plv > 0.9


def test_identical_and_flat_signals_give_zero(config):
    noise = np.random.default_rng(1).standard_normal(len(T))
    identical = np.tile(noise, (4, 1))

    for window in (identical, np.zeros((4, len(T)))):
        values = extract_wpli_features(window, FS, config).values()
        assert list(values) == pytest.approx([0.0] * 30)


def test_table_goes_through_preprocessing_and_windowing(config, tmp_path):
    signal = np.random.default_rng(2).standard_normal((130 * FS, 4))
    path = tmp_path / "s01_ex05.parquet"
    pd.DataFrame(signal, columns=["T7", "F8", "Cz", "P4"]).to_parquet(path)

    recordings = pd.DataFrame(
        [{"subject": 1, "experiment": 5, "session": 0, "path": str(path)}]
    )
    table = build_feature_table(recordings, config)

    assert table.shape == (59, 5 + 30)
    assert "wpli__T7-F8__delta" in table.columns
    assert np.isfinite(table.iloc[:, 5:].to_numpy()).all()
