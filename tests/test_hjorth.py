"""Tests for F4: Hjorth parameters and statistical moments."""

import numpy as np
import pytest

from src.features.hjorth import extract_hjorth_features
from src.features.spectral import SAMPLING_FREQUENCY

WINDOW_SIZE = 4 * SAMPLING_FREQUENCY  # 4 s windows

def test_constant_signal():
    """A constant signal should have zero activity and moments."""

    signal = np.ones(WINDOW_SIZE) * 5.0

    features = extract_hjorth_features(signal)

    assert features["hjorth_activity"] == 0.0
    assert features["hjorth_mobility"] == 0.0
    assert features["hjorth_complexity"] == 0.0
    assert features["std"] == 0.0
    assert features["skewness"] == 0.0
    assert features["kurtosis"] == 0.0


def test_sinusoidal_signal():
    """A sinusoidal signal should produce finite Hjorth parameters."""

    time = np.arange(WINDOW_SIZE) / SAMPLING_FREQUENCY

    signal = np.sin(2 * np.pi * 10 * time)

    features = extract_hjorth_features(signal)

    assert features["hjorth_activity"] > 0
    assert features["hjorth_mobility"] > 0
    assert features["hjorth_complexity"] > 0
    assert features["std"] > 0

    assert np.isfinite(features["hjorth_activity"])
    assert np.isfinite(features["hjorth_mobility"])
    assert np.isfinite(features["hjorth_complexity"])


def test_gaussian_noise_moments():
    """Gaussian noise should have skewness and excess kurtosis near zero."""

    rng = np.random.default_rng(42)

    signal = rng.normal(0, 1, WINDOW_SIZE)

    features = extract_hjorth_features(signal)

    assert abs(features["skewness"]) < 0.3
    assert abs(features["kurtosis"]) < 0.5


def test_positive_skewness():
    """A signal with a positive outlier should have positive skewness."""

    signal = np.zeros(WINDOW_SIZE)
    signal[-1] = 20.0

    features = extract_hjorth_features(signal)

    assert features["skewness"] > 0


def test_positive_excess_kurtosis():
    """An impulsive signal should have positive excess kurtosis."""

    signal = np.zeros(WINDOW_SIZE)
    signal[WINDOW_SIZE // 2] = 20.0

    features = extract_hjorth_features(signal)

    assert features["kurtosis"] > 0


def test_all_features_are_finite():
    """All extracted features should be finite."""

    rng = np.random.default_rng(123)

    signal = rng.normal(size=WINDOW_SIZE)

    features = extract_hjorth_features(signal)

    assert all(
        np.isfinite(value)
        for value in features.values()
    )


def test_invalid_signal_length():
    """Signals shorter than 1 second should raise ValueError."""

    signal = np.zeros(SAMPLING_FREQUENCY - 1)

    with pytest.raises(ValueError):
        extract_hjorth_features(signal)


def test_invalid_signal_dimensions():
    """Two-dimensional signals should raise ValueError."""

    signal = np.zeros((4, WINDOW_SIZE))

    with pytest.raises(ValueError):
        extract_hjorth_features(signal)


def test_signal_with_nan():
    """Signals containing NaN should raise ValueError."""

    signal = np.zeros(WINDOW_SIZE)
    signal[100] = np.nan

    with pytest.raises(ValueError):
        extract_hjorth_features(signal)


def test_signal_with_infinity():
    """Signals containing infinity should raise ValueError."""

    signal = np.zeros(WINDOW_SIZE)
    signal[100] = np.inf

    with pytest.raises(ValueError):
        extract_hjorth_features(signal)


def test_expected_feature_names():
    """The function should return exactly six features."""

    signal = np.random.default_rng(42).normal(size=WINDOW_SIZE)

    features = extract_hjorth_features(signal)

    expected = {
        "hjorth_activity",
        "hjorth_mobility",
        "hjorth_complexity",
        "std",
        "skewness",
        "kurtosis",
    }

    assert set(features.keys()) == expected
