
"""Unit tests for EEG duration truncation and sliding-window segmentation."""

from pathlib import Path

import numpy as np
import pytest
import yaml

from src.preprocess.windowing import (
    truncate_signal,
    sliding_windows,
    window_recording,
)


ROOT = Path(__file__).resolve().parents[1]
FS = 200


@pytest.fixture
def config():
    """Load the project configuration."""

    with (ROOT / "configs" / "default.yaml").open() as file:
        return yaml.safe_load(file)


def make_signal(n_samples):
    """Create distinguishable synthetic EEG channels."""

    samples = np.arange(n_samples, dtype=np.float64)

    return np.stack([
        samples + channel * 100000
        for channel in range(4)
    ])


# ==================================================
# 1. Duration truncation
# ==================================================


def test_truncate_long_recording():

    signal = make_signal(44164)

    truncated = truncate_signal(signal, FS, 120)

    assert truncated.shape == (4, 24000)

    np.testing.assert_array_equal(
        truncated,
        signal[:, :24000]
    )


def test_truncate_short_recording():

    signal = make_signal(14971)

    truncated = truncate_signal(signal, FS, 120)

    assert truncated.shape == (4, 14971)

    np.testing.assert_array_equal(
        truncated,
        signal
    )


def test_truncate_exact_duration():

    signal = make_signal(24000)

    truncated = truncate_signal(signal, FS, 120)

    assert truncated.shape == signal.shape

    np.testing.assert_array_equal(
        truncated,
        signal
    )


@pytest.mark.parametrize(
    "duration",
    [0, -1, np.nan, np.inf]
)
def test_invalid_duration_cap(duration):

    signal = make_signal(24000)

    with pytest.raises(ValueError):
        truncate_signal(signal, FS, duration)


def test_duration_cap_below_one_sample():

    signal = make_signal(24000)

    with pytest.raises(ValueError):
        truncate_signal(signal, FS, 0.001)


# ==================================================
# 2. Default sliding-window behaviour
# ==================================================


def test_default_window_count():

    signal = make_signal(24000)

    windows = sliding_windows(
        signal,
        FS,
        length_s=4,
        overlap=0.5
    )

    assert windows.shape == (59, 4, 800)


def test_first_and_last_windows():

    signal = make_signal(24000)

    windows = sliding_windows(signal, FS, 4, 0.5)

    np.testing.assert_array_equal(
        windows[0],
        signal[:, :800]
    )

    np.testing.assert_array_equal(
        windows[-1],
        signal[:, 23200:24000]
    )


def test_exact_overlap():

    signal = make_signal(24000)

    windows = sliding_windows(signal, FS, 4, 0.5)

    np.testing.assert_array_equal(
        windows[:-1, :, 400:],
        windows[1:, :, :400]
    )


def test_channel_order():

    signal = make_signal(24000)

    windows = sliding_windows(signal, FS, 4, 0.5)

    for channel in range(4):

        np.testing.assert_array_equal(
            windows[0, channel],
            signal[channel, :800]
        )


# ==================================================
# 3. Alternative experimental configurations
# ==================================================


@pytest.mark.parametrize(
    "length_s, overlap, expected_windows, expected_samples",
    [
        (2, 0.0, 60, 400),
        (2, 0.5, 119, 400),
        (4, 0.0, 30, 800),
        (4, 0.5, 59, 800),
        (8, 0.0, 15, 1600),
        (8, 0.5, 29, 1600),
    ]
)
def test_alternative_window_settings(
    length_s,
    overlap,
    expected_windows,
    expected_samples
):

    signal = make_signal(24000)

    windows = sliding_windows(
        signal,
        FS,
        length_s,
        overlap
    )

    assert windows.shape == (
        expected_windows,
        4,
        expected_samples
    )


# ==================================================
# 4. Boundary conditions
# ==================================================


@pytest.mark.parametrize(
    "n_samples, expected_windows",
    [
        (14971, 36),
        (23356, 57),
        (23904, 58),
        (24000, 59),
        (800, 1),
        (799, 0),
    ]
)
def test_recording_lengths(
    n_samples,
    expected_windows
):

    signal = make_signal(n_samples)

    windows = sliding_windows(signal, FS, 4, 0.5)

    assert windows.shape == (
        expected_windows,
        4,
        800
    )


def test_incomplete_final_window_is_discarded():

    signal = make_signal(1000)

    windows = sliding_windows(signal, FS, 4, 0.5)

    assert windows.shape == (1, 4, 800)

    np.testing.assert_array_equal(
        windows[0],
        signal[:, :800]
    )


# ==================================================
# 5. Invalid settings
# ==================================================


@pytest.mark.parametrize(
    "length_s",
    [0, -4, np.nan, np.inf, 0.001]
)
def test_invalid_window_length(length_s):

    signal = make_signal(24000)

    with pytest.raises(ValueError):
        sliding_windows(signal, FS, length_s, 0.5)


@pytest.mark.parametrize(
    "overlap",
    [-0.1, 1.0, 1.5, np.nan, np.inf]
)
def test_invalid_overlap(overlap):

    signal = make_signal(24000)

    with pytest.raises(ValueError):
        sliding_windows(signal, FS, 4, overlap)


def test_zero_sample_stride():

    signal = make_signal(24000)

    with pytest.raises(ValueError):
        sliding_windows(signal, FS, 4, 0.99999)


# ==================================================
# 6. Input preservation
# ==================================================


def test_input_is_not_modified():

    signal = make_signal(24000)

    original = signal.copy()

    truncate_signal(signal, FS, 120)

    windows = sliding_windows(signal, FS, 4, 0.5)

    windows[0, 0, 0] = -999

    np.testing.assert_array_equal(
        signal,
        original
    )


# ==================================================
# 7. Configuration integration
# ==================================================


def test_default_configuration(config):

    signal = make_signal(44164)

    windows = window_recording(signal, FS, config)

    assert windows.shape == (59, 4, 800)


def test_custom_configuration(config):

    signal = make_signal(24000)

    config["preprocess"]["max_duration_s"] = 60
    config["window"]["length_s"] = 2
    config["window"]["overlap"] = 0

    windows = window_recording(signal, FS, config)

    assert windows.shape == (30, 4, 400)
