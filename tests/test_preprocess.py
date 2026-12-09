
"""Unit tests for the EEG preprocessing pipeline."""

from pathlib import Path

import numpy as np
import pytest
import yaml

from src.preprocess.pipeline import (
    validate_signal,
    resample_signal,
    detrend_signal,
    notch_filter,
    bandpass_filter,
    preprocess,
)


ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture
def config():
    """Load the project configuration."""

    with open(ROOT / "configs" / "default.yaml") as file:
        return yaml.safe_load(file)


def make_sine(frequency, fs=200, duration=20):
    """Generate a sine wave with unit amplitude."""

    time = np.arange(int(fs * duration)) / fs

    return np.sin(2 * np.pi * frequency * time)


def four_channels(signal):
    """Create four identical test channels."""

    return np.vstack([signal] * 4)


def frequency_amplitude(signal, frequency, fs):
    """Estimate amplitude at a known frequency.

    Ignore two seconds at both boundaries to reduce
    the influence of filter edge effects.
    """

    edge = int(2 * fs)

    signal = signal[edge:-edge]

    time = np.arange(len(signal)) / fs

    basis = np.exp(-2j * np.pi * frequency * time)

    return 2 * np.abs(np.mean(signal * basis))


def test_invalid_channel_count():
    signal = np.zeros((3, 4000))

    with pytest.raises(ValueError):
        validate_signal(signal, 200)


def test_nan_values():
    signal = np.zeros((4, 4000))
    signal[0, 100] = np.nan

    with pytest.raises(ValueError):
        validate_signal(signal, 200)


def test_infinite_values():
    signal = np.zeros((4, 4000))
    signal[0, 100] = np.inf

    with pytest.raises(ValueError):
        validate_signal(signal, 200)


def test_invalid_sampling_frequency():
    signal = np.zeros((4, 4000))

    with pytest.raises(ValueError):
        validate_signal(signal, 0)


def test_resampling_same_frequency():
    signal = four_channels(make_sine(10))

    result, fs = resample_signal(signal, 200, 200)

    assert fs == 200
    assert np.array_equal(signal, result)


def test_upsampling():
    signal = four_channels(make_sine(10, fs=100))

    result, fs = resample_signal(signal, 100, 200)

    assert fs == 200
    assert result.shape == (4, 4000)

    amplitude = frequency_amplitude(result[0], 10, fs)

    assert 0.95 < amplitude < 1.05


def test_downsampling():
    signal = four_channels(make_sine(10, fs=400))

    result, fs = resample_signal(signal, 400, 200)

    assert fs == 200
    assert result.shape == (4, 4000)

    amplitude = frequency_amplitude(result[0], 10, fs)

    assert 0.95 < amplitude < 1.05


def test_linear_detrending():
    time = np.arange(4000) / 200

    signal = four_channels(500 + 3 * time)

    result = detrend_signal(signal)

    assert np.allclose(result, 0, atol=1e-10)


def test_notch_filter():
    signal = four_channels(
        make_sine(10) + make_sine(50)
    )

    result = notch_filter(signal, 200, 50, 30)

    amplitude_10 = frequency_amplitude(result[0], 10, 200)
    amplitude_50 = frequency_amplitude(result[0], 50, 200)

    assert 0.95 < amplitude_10 < 1.05
    assert amplitude_50 < 0.05


def test_bandpass_filter():
    signal = four_channels(
        make_sine(0.2)
        + make_sine(10)
        + make_sine(80)
    )

    result = bandpass_filter(signal, 200, 1, 45, 4)

    amplitude_low = frequency_amplitude(result[0], 0.2, 200)
    amplitude_alpha = frequency_amplitude(result[0], 10, 200)
    amplitude_high = frequency_amplitude(result[0], 80, 200)

    assert amplitude_low < 0.05
    assert 0.95 < amplitude_alpha < 1.05
    assert amplitude_high < 0.05


def test_invalid_bandpass():
    signal = four_channels(make_sine(10))

    with pytest.raises(ValueError):
        bandpass_filter(signal, 200, 1, 110, 4)


def test_pipeline_shape(config):
    signal = four_channels(make_sine(10))

    cleaned, fs = preprocess(signal, 200, config)

    assert cleaned.shape == signal.shape
    assert fs == 200
    assert np.isfinite(cleaned).all()


def test_pipeline_frequency_components(config):
    time = np.arange(4000) / 200

    signal = four_channels(
        500
        + 3 * time
        + make_sine(0.2)
        + make_sine(10)
        + make_sine(50)
        + make_sine(80)
    )

    cleaned, fs = preprocess(signal, 200, config)

    alpha = frequency_amplitude(cleaned[0], 10, fs)

    assert 0.95 < alpha < 1.05

    for frequency in [0.2, 50, 80]:
        amplitude = frequency_amplitude(
            cleaned[0], frequency, fs
        )

        assert amplitude < 0.05


def test_pipeline_preserves_input(config):
    signal = four_channels(make_sine(10))

    original = signal.copy()

    preprocess(signal, 200, config)

    assert np.array_equal(signal, original)


def test_pipeline_preserves_channel_order(config):
    frequencies = [3, 6, 10, 20]

    signal = np.vstack([
        make_sine(frequency)
        for frequency in frequencies
    ])

    cleaned, fs = preprocess(signal, 200, config)

    for channel, frequency in enumerate(frequencies):
        amplitude = frequency_amplitude(
            cleaned[channel], frequency, fs
        )

        assert amplitude > 0.90
