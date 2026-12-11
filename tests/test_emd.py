from copy import deepcopy
from pathlib import Path

import numpy as np
import pytest
import yaml

from src.preprocess.emd import (decompose_channel, reconstruct_channel, apply_emd)

from src.preprocess.pipeline import (
    validate_signal,
    resample_signal,
    detrend_signal,
    notch_filter,
    bandpass_filter,
    preprocess,
)


ATOL = 1e-10
RTOL = 1e-10
FS = 200

PROJECT_ROOT = Path(__file__).resolve().parents[1]


# ============================================================
# TEST FIXTURES
# ============================================================


@pytest.fixture
def synthetic_channel():
    """Create a channel containing three known oscillations."""
    t = np.arange(800) / FS

    return (
        2.0 * np.sin(2 * np.pi * 40 * t)
        + 5.0 * np.sin(2 * np.pi * 10 * t)
        + 3.0 * np.sin(2 * np.pi * 3 * t)
    )


@pytest.fixture
def synthetic_signal():
    """Create four channels with different signal characteristics."""
    t = np.arange(800) / FS

    return np.vstack([
        2.0 * np.sin(2 * np.pi * 40 * t)
        + 5.0 * np.sin(2 * np.pi * 10 * t)
        + 3.0 * np.sin(2 * np.pi * 3 * t),

        3.0 * np.sin(2 * np.pi * 30 * t)
        + 4.0 * np.sin(2 * np.pi * 8 * t),

        1.5 * np.sin(2 * np.pi * 35 * t)
        + 6.0 * np.sin(2 * np.pi * 12 * t),

        2.0 * np.sin(2 * np.pi * 25 * t)
        + 3.0 * np.sin(2 * np.pi * 5 * t),
    ])


@pytest.fixture
def known_components():
    """Provide deterministic components for reconstruction tests."""
    imfs = np.array([
        [1.0, -1.0, 1.0, -1.0],
        [2.0, 2.0, -2.0, -2.0],
        [3.0, 1.0, -1.0, -3.0],
    ])
    residue = np.array([0.5, 1.0, 1.5, 2.0])

    return imfs, residue


@pytest.fixture
def config():
    """Load the actual project configuration."""
    path = PROJECT_ROOT / "configs" / "default.yaml"

    with path.open(encoding="utf-8") as file:
        return yaml.safe_load(file)


# 1. DECOMPOSITION TESTS


def test_decomposition_shapes(synthetic_channel):
    """IMFs and residue preserve the original sample count."""
    imfs, residue = decompose_channel(synthetic_channel)

    assert imfs.ndim == 2
    assert imfs.shape[0] >= 1
    assert imfs.shape[1] == synthetic_channel.size

    assert residue.shape == synthetic_channel.shape


def test_decomposition_dtype(synthetic_channel):
    """Decomposition returns float64 arrays."""
    imfs, residue = decompose_channel(synthetic_channel)

    assert imfs.dtype == np.float64
    assert residue.dtype == np.float64


def test_decomposition_finite(synthetic_channel):
    """All extracted components must be finite."""
    imfs, residue = decompose_channel(synthetic_channel)

    assert np.isfinite(imfs).all()
    assert np.isfinite(residue).all()


def test_imfs_plus_residue_rebuild_input(synthetic_channel):
    """Mandatory D7 acceptance test: complete reconstruction."""
    imfs, residue = decompose_channel(synthetic_channel)
    rebuilt = imfs.sum(axis=0) + residue

    np.testing.assert_allclose(rebuilt, synthetic_channel, atol=ATOL, rtol=RTOL)


def test_decomposition_preserves_input(synthetic_channel):
    """Decomposition must not modify the source channel."""
    original = synthetic_channel.copy()

    decompose_channel(synthetic_channel)

    np.testing.assert_array_equal(synthetic_channel, original)


def test_decomposition_is_repeatable(synthetic_channel):
    """Standard EMD should be repeatable for identical input."""
    imfs_a, residue_a = decompose_channel(synthetic_channel)
    imfs_b, residue_b = decompose_channel(synthetic_channel)

    np.testing.assert_allclose(imfs_a, imfs_b, atol=ATOL, rtol=RTOL)

    np.testing.assert_allclose(residue_a, residue_b, atol=ATOL, rtol=RTOL)


# 2. RECONSTRUCTION TESTS

def test_reconstruct_all_components(known_components):
    """An empty removal list retains every component."""
    imfs, residue = known_components
    expected = residue + imfs.sum(axis=0)
    actual = reconstruct_channel(imfs, residue, [])

    np.testing.assert_array_equal(actual, expected)


def test_reconstruct_without_first_imf(known_components):
    """Index zero removes only the first IMF."""
    imfs, residue = known_components
    expected = residue + imfs[1] + imfs[2]
    actual = reconstruct_channel(imfs, residue, [0])

    np.testing.assert_array_equal(actual, expected)


def test_reconstruct_without_multiple_imfs(known_components):
    """Multiple specified components can be removed."""
    imfs, residue = known_components
    expected = residue + imfs[1]
    actual = reconstruct_channel(imfs, residue, [0, 2])

    np.testing.assert_array_equal(actual, expected)


def test_reconstruct_without_middle_imf(known_components):
    """Removing a middle IMF preserves the other components."""
    imfs, residue = known_components
    expected = residue + imfs[0] + imfs[2]
    actual = reconstruct_channel(imfs, residue, [1])

    np.testing.assert_array_equal(actual, expected)


def test_remove_all_imfs_preserves_residue(known_components):
    """Removing every IMF must never remove the residue."""
    imfs, residue = known_components
    actual = reconstruct_channel(imfs, residue, [0, 1, 2])

    np.testing.assert_array_equal(actual, residue)


def test_missing_imf_is_ignored(known_components):
    """Unavailable indices do not affect reconstruction."""
    imfs, residue = known_components
    expected = residue + imfs.sum(axis=0)
    actual = reconstruct_channel(imfs, residue, [99])

    np.testing.assert_array_equal(actual, expected)


def test_existing_and_missing_imfs(known_components):
    """Available indices are removed; unavailable ones are ignored."""
    imfs, residue = known_components
    expected = residue + imfs[1] + imfs[2]
    actual = reconstruct_channel(imfs, residue, [0, 99])

    np.testing.assert_array_equal(actual, expected)


def test_removal_index_order_is_irrelevant(known_components):
    """Different orders of the same indices give equal results."""
    imfs, residue = known_components
    first = reconstruct_channel(imfs, residue, [0, 2])
    second = reconstruct_channel(imfs, residue, [2, 0])

    np.testing.assert_array_equal(first, second)


def test_reconstruction_preserves_inputs(known_components):
    """Reconstruction must not modify IMFs or residue."""
    imfs, residue = known_components
    original_imfs = imfs.copy()
    original_residue = residue.copy()
    reconstructed = reconstruct_channel(imfs, residue, [0])

    np.testing.assert_array_equal(imfs, original_imfs)
    np.testing.assert_array_equal(residue, original_residue)

    assert not np.shares_memory(reconstructed, residue)


def test_real_emd_first_imf_removal(synthetic_channel):
    """Reconstructed signal equals input minus extracted IMF 1."""
    imfs, residue = decompose_channel(synthetic_channel)
    actual = reconstruct_channel(imfs, residue, [0])
    expected = synthetic_channel - imfs[0]

    np.testing.assert_allclose(actual, expected, atol=ATOL, rtol=RTOL)


# 3. EDGE CASES

@pytest.mark.parametrize("value", [0.0, 5.0, -5.0])
def test_constant_channel(value):
    """Constant signals are preserved entirely as residue."""
    channel = np.full(800, value)
    imfs, residue = decompose_channel(channel)

    assert imfs.shape == (0, 800)

    np.testing.assert_array_equal(residue, channel)

    actual = reconstruct_channel(imfs, residue, [0])

    np.testing.assert_array_equal(actual, channel)


@pytest.mark.parametrize(
    "channel",
    [
        np.arange(20, dtype=float),
        np.arange(20, dtype=float)[::-1],
        np.array([0.0, 0.0, 1.0, 1.0, 2.0]),
    ],
)
def test_monotonic_channel(channel):
    """Monotonic signals are preserved without IMF removal."""
    imfs, residue = decompose_channel(channel)

    assert imfs.shape == (0, channel.size)

    np.testing.assert_array_equal(residue, channel)


def test_two_sample_channel():
    """The minimum supported channel length is two samples."""
    channel = np.array([1.0, 2.0])
    imfs, residue = decompose_channel(channel)

    assert imfs.shape == (0, 2)

    np.testing.assert_array_equal(residue, channel)


def test_empty_imf_matrix():
    """Reconstruction supports a channel with no extracted IMFs."""
    residue = np.array([1.0, 2.0, 3.0])
    imfs = np.empty((0, 3))
    actual = reconstruct_channel(imfs, residue, [0])

    np.testing.assert_array_equal(actual, residue)


# 4. FOUR-CHANNEL PROCESSING

def test_four_channel_output_shape(synthetic_signal):
    """EMD preserves the complete signal shape."""
    actual = apply_emd(synthetic_signal, [0])

    assert actual.shape == synthetic_signal.shape
    assert actual.dtype == np.float64
    assert np.isfinite(actual).all()


def test_four_channel_complete_reconstruction(synthetic_signal):
    """Retaining all IMFs reconstructs every channel."""
    actual = apply_emd(synthetic_signal, [])

    np.testing.assert_allclose(actual, synthetic_signal, atol=ATOL, rtol=RTOL)


def test_channel_order_preserved(synthetic_signal):
    """Each output channel corresponds to the same input channel."""
    actual = apply_emd(synthetic_signal, [0])

    for index in range(4):

        imfs, residue = decompose_channel(synthetic_signal[index])

        expected = reconstruct_channel(imfs, residue, [0])

        np.testing.assert_allclose(actual[index], expected, atol=ATOL, rtol=RTOL)


def test_channel_independence(synthetic_signal):
    """Changing F8 must not change T7, Cz or P4."""
    reference = apply_emd(synthetic_signal, [0])
    modified = synthetic_signal.copy()
    t = np.arange(modified.shape[1]) / FS

    modified[1] += (100.0 * np.sin(2 * np.pi * 20 * t))

    actual = apply_emd(modified, [0])

    np.testing.assert_array_equal(actual[[0, 2, 3]], reference[[0, 2, 3]])

    assert not np.allclose(actual[1], reference[1])


def test_four_channel_input_preservation(synthetic_signal):
    """Processing must not alter or share memory with the input."""
    original = synthetic_signal.copy()
    actual = apply_emd(synthetic_signal, [0])

    np.testing.assert_array_equal(synthetic_signal, original)

    assert not np.shares_memory(actual, synthetic_signal)


def test_mixed_constant_and_oscillatory_channels(synthetic_signal):
    """A constant channel is preserved among oscillatory channels."""
    signal = synthetic_signal.copy()
    signal[2] = 5.0
    actual = apply_emd(signal, [0])

    np.testing.assert_array_equal(actual[2], signal[2])

    assert actual.shape == signal.shape
    assert np.isfinite(actual).all()


# 5. INVALID INPUT TESTS

@pytest.mark.parametrize(
    "channel",
    [
        np.array([]),
        np.array([1.0]),
        np.ones((1, 10)),
        np.array([1.0, np.nan]),
        np.array([1.0, np.inf]),
        np.array([1.0, -np.inf]),
        np.array([1.0 + 2.0j, 3.0]),
        np.array(["a", "b"]),
        np.array([True, False]),
        np.array(5.0),
    ],
)
def test_invalid_channel(channel):
    """Invalid channel arrays must be rejected."""
    with pytest.raises(ValueError):
        decompose_channel(channel)


@pytest.mark.parametrize(
    "signal",
    [
        np.ones(800),
        np.ones((3, 800)),
        np.ones((5, 800)),
        np.ones((4, 1)),
        np.ones((4, 0)),
        np.ones((4, 10, 2)),
        np.full((4, 10), np.nan),
        np.full((4, 10), np.inf),
        np.full((4, 10), 1.0 + 2.0j),
        np.full((4, 10), True),
    ],
)
def test_invalid_multichannel_signal(signal):
    """Invalid four-channel inputs must be rejected."""
    with pytest.raises(ValueError):
        apply_emd(signal, [0])


@pytest.mark.parametrize(
    "drop_imfs",
    [[-1], [0, 0], [1.5], [True], [np.bool_(False)], ["0"], "0", None, 0],
)
def test_invalid_removal_indices(known_components, drop_imfs):
    """Invalid IMF removal configurations must be rejected."""
    imfs, residue = known_components

    with pytest.raises(ValueError):
        reconstruct_channel(imfs, residue, drop_imfs)


@pytest.mark.parametrize("drop_imfs", [[-1], [0, 0], [1.5], [True], None])
def test_apply_emd_rejects_invalid_indices(synthetic_signal, drop_imfs):
    """Four-channel processing validates removal indices."""
    with pytest.raises(ValueError):
        apply_emd(synthetic_signal, drop_imfs)


def test_numpy_integer_removal_index(known_components):
    """NumPy integer indices are valid integer indices."""
    imfs, residue = known_components
    actual = reconstruct_channel(imfs, residue, [np.int64(0)])
    expected = residue + imfs[1] + imfs[2]

    np.testing.assert_array_equal(actual, expected)


def test_invalid_imf_dimensions():
    """IMFs must be a two-dimensional array."""
    with pytest.raises(ValueError):
        reconstruct_channel(np.ones(10), np.ones(10), [])


def test_mismatched_component_lengths():
    """IMFs and residue must have matching sample lengths."""
    with pytest.raises(ValueError):
        reconstruct_channel(np.ones((2, 10)), np.ones(20), [])


def test_nonfinite_imfs():
    """NaN values in extracted components are rejected."""
    imfs = np.array([[1.0, np.nan]])
    residue = np.zeros(2)

    with pytest.raises(ValueError):
        reconstruct_channel(imfs, residue, [])


def test_nonfinite_residue():
    """Infinite values in residue are rejected."""
    imfs = np.ones((1, 2))
    residue = np.array([1.0, np.inf])

    with pytest.raises(ValueError):
        reconstruct_channel(imfs, residue, [])


def test_reconstruction_overflow():
    """Nonfinite numerical reconstruction must be rejected."""
    imfs = np.full((2, 4), 1e308)
    residue = np.zeros(4)

    with pytest.raises(ValueError):
        reconstruct_channel(imfs, residue, [])


# 6. CONFIGURATION AND PIPELINE INTEGRATION

def test_emd_disabled_by_default(config):
    """Mandatory D7 requirement: default configuration is disabled."""
    settings = config["preprocess"]["emd"]

    assert settings["enabled"] is False
    assert settings["drop_imfs"] == [0]


def test_emd_disabled_preserves_d3_baseline(synthetic_signal, config):
    """Disabled EMD must exactly preserve conventional filtering."""
    settings = config["preprocess"]
    expected = validate_signal(synthetic_signal, FS)
    expected, expected_fs = resample_signal(expected, FS, settings["target_fs"])
    expected = detrend_signal(expected)
    expected = notch_filter(
        expected,
        expected_fs,
        settings["notch_hz"],
        settings["notch_q"],
    )
    low_hz, high_hz = settings["bandpass_hz"]
    expected = bandpass_filter(
        expected,
        expected_fs,
        low_hz,
        high_hz,
        settings["filter_order"],
    )
    expected = validate_signal(expected, expected_fs)
    actual, actual_fs = preprocess(synthetic_signal, FS, config)

    np.testing.assert_array_equal(actual, expected)

    assert actual_fs == expected_fs


def test_disabled_pipeline_does_not_call_emd(synthetic_signal, config, monkeypatch):
    """The disabled branch must bypass EMD completely."""
    def forbidden_emd(*args, **kwargs):

        pytest.fail("EMD was called while disabled.")

    monkeypatch.setattr("src.preprocess.emd.apply_emd", forbidden_emd)

    config["preprocess"]["emd"]["enabled"] = False
    actual, actual_fs = preprocess(synthetic_signal, FS, config)

    assert actual.shape == synthetic_signal.shape
    assert actual_fs == FS


def test_emd_enabled_without_removal(synthetic_signal, config):
    """Enabling EMD without removal preserves the filtered signal."""
    baseline, baseline_fs = preprocess(synthetic_signal, FS, config)
    config["preprocess"]["emd"]["enabled"] = True
    config["preprocess"]["emd"]["drop_imfs"] = []
    actual, actual_fs = preprocess(synthetic_signal, FS, config)

    np.testing.assert_allclose(actual, baseline, atol=ATOL, rtol=RTOL)

    assert actual_fs == baseline_fs


def test_emd_enabled_with_first_imf_removal(synthetic_signal, config):
    """The enabled pipeline applies the configured IMF removal."""
    baseline, baseline_fs = preprocess(synthetic_signal, FS, config)
    config["preprocess"]["emd"]["enabled"] = True
    config["preprocess"]["emd"]["drop_imfs"] = [0]
    actual, actual_fs = preprocess(synthetic_signal, FS, config)
    expected = apply_emd(baseline, [0])

    np.testing.assert_allclose(actual, expected, atol=ATOL, rtol=RTOL)

    assert not np.allclose(actual, baseline)

    assert actual.shape == baseline.shape
    assert actual_fs == baseline_fs


def test_emd_pipeline_uses_configured_indices(synthetic_signal, config, monkeypatch):
    """The configured removal indices reach apply_emd."""
    baseline, baseline_fs = preprocess(synthetic_signal, FS, config)
    calls = []

    def spy_emd(signal, drop_imfs):

        calls.append(list(drop_imfs))

        np.testing.assert_array_equal(signal, baseline)

        return signal.copy()

    monkeypatch.setattr("src.preprocess.emd.apply_emd", spy_emd)

    config["preprocess"]["emd"]["enabled"] = True
    config["preprocess"]["emd"]["drop_imfs"] = [0, 2]
    actual, actual_fs = preprocess(synthetic_signal, FS, config)

    assert calls == [[0, 2]]

    np.testing.assert_array_equal(actual, baseline)

    assert actual_fs == baseline_fs


def test_emd_pipeline_preserves_input_and_config(synthetic_signal, config):
    """EMD-enabled preprocessing must not modify its inputs."""
    config["preprocess"]["emd"]["enabled"] = True
    original_signal = synthetic_signal.copy()
    original_config = deepcopy(config)

    preprocess(synthetic_signal, FS, config)

    np.testing.assert_array_equal(synthetic_signal, original_signal)

    assert config == original_config


@pytest.mark.parametrize("enabled", ["true", "false", 1, 0, None])
def test_invalid_emd_configuration_switch(synthetic_signal, config, enabled):
    """Only Boolean values may enable or disable EMD."""
    config["preprocess"]["emd"]["enabled"] = enabled

    with pytest.raises(ValueError, match="Boolean"):
        preprocess(synthetic_signal, FS, config)


def test_pipeline_rejects_invalid_removal_indices(synthetic_signal, config):
    """Invalid removal indices are rejected when EMD is enabled."""
    config["preprocess"]["emd"]["enabled"] = True
    config["preprocess"]["emd"]["drop_imfs"] = [-1]

    with pytest.raises(ValueError):
        preprocess(synthetic_signal, FS, config)
