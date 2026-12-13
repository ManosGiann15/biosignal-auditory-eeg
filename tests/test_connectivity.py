"""Tests for F5: coherence and PLV."""

import numpy as np
import pandas as pd
import pytest

from src.features.connectivity import (
    build_feature_table,
    extract_connectivity_features,
)
from src.features.spectral import SAMPLING_FREQUENCY, load_config

FS = SAMPLING_FREQUENCY
N = 4 * FS


@pytest.fixture
def config():
    return load_config()


def test_identical_signals_give_one(config):
    noise = np.random.default_rng(0).standard_normal(N)
    features = extract_connectivity_features(np.tile(noise, (4, 1)), FS, config)

    assert list(features.values()) == pytest.approx([1.0] * 60)


def test_independent_noise_gives_lower_values(config):
    rng = np.random.default_rng(1)
    runs = [
        extract_connectivity_features(rng.standard_normal((4, N)), FS, config)
        for _ in range(20)
    ]
    mean = pd.DataFrame(runs).mean()

    assert mean.max() < 0.5


def test_constant_phase_lag_gives_high_plv(config):
    t = np.arange(N) / FS
    a = np.sin(2 * np.pi * 10 * t)
    b = np.sin(2 * np.pi * 10 * t + np.pi / 2)

    features = extract_connectivity_features(np.stack([a, b, a, b]), FS, config)

    assert features["plv__T7-F8__alpha"] > 0.99


def test_flat_channel_gives_zero(config):
    window = np.random.default_rng(2).standard_normal((4, N))
    window[0] = 0.0

    features = extract_connectivity_features(window, FS, config)

    assert features["coh__T7-F8__alpha"] == 0.0
    assert features["plv__T7-F8__alpha"] == 0.0


def test_table_goes_through_preprocessing_and_windowing(config, tmp_path):
    # 130 s: D4 must cap it to 120 s, which gives 59 windows
    signal = np.random.default_rng(3).standard_normal((130 * FS, 4))
    path = tmp_path / "s01_ex05.parquet"
    pd.DataFrame(signal, columns=["T7", "F8", "Cz", "P4"]).to_parquet(path)

    recordings = pd.DataFrame(
        [{"subject": 1, "experiment": 5, "session": 0, "path": str(path)}]
    )
    table = build_feature_table(recordings, config)

    assert table.shape == (59, 5 + 60)
    assert "coh__T7-F8__delta" in table.columns
    assert "plv__Cz-P4__gamma" in table.columns
    assert np.isfinite(table.iloc[:, 5:].to_numpy()).all()
