
"""Unit tests for D5 EEG signal quality diagnostics."""

import numpy as np
import pandas as pd
import pytest

from src.data.loader import CHANNELS

from scripts.assess_signal_quality import (
    channel_statistics,
    iqr_bounds,
    flag_sd_outliers,
)

from scripts.compare_filtered_data import (
    read_sample_indices,
    verify_sample_alignment,
    compute_psd,
    band_power,
    power_ratio_db,
)


FS = 200


def make_sine(frequency=10, amplitude=2, duration=20):

    time = np.arange(
        int(duration * FS)
    ) / FS

    signal = amplitude * np.sin(
        2 * np.pi * frequency * time
    )

    return np.tile(signal, (4, 1))


def test_channel_statistics_known_values():

    signal = np.tile(
        [-2.0, 0.0, 2.0],
        (4, 1),
    )

    table = channel_statistics(signal)

    assert len(table) == 4

    np.testing.assert_allclose(
        table["mean"],
        0,
    )

    np.testing.assert_allclose(
        table["std"],
        np.sqrt(8 / 3),
    )

    np.testing.assert_allclose(
        table["minimum"],
        -2,
    )

    np.testing.assert_allclose(
        table["maximum"],
        2,
    )

    np.testing.assert_allclose(
        table["peak_to_peak"],
        4,
    )

    assert not table["flat_channel"].any()


def test_channel_statistics_order():

    signal = np.zeros((4, 100))

    for index in range(4):
        signal[index] = index

    table = channel_statistics(signal)

    assert table["channel"].tolist() == list(CHANNELS)

    np.testing.assert_allclose(
        table["mean"],
        [0, 1, 2, 3],
    )


def test_flat_channels():

    signal = np.ones((4, 100)) * 10

    table = channel_statistics(signal)

    assert table["flat_channel"].all()

    np.testing.assert_allclose(
        table["std"],
        0,
    )


@pytest.mark.parametrize(
    "shape",
    [
        (3, 100),
        (5, 100),
        (100,),
        (4, 0),
    ],
)
def test_invalid_signal_shape(shape):

    signal = np.zeros(shape)

    with pytest.raises(ValueError):
        channel_statistics(signal)


@pytest.mark.parametrize(
    "value",
    [np.nan, np.inf, -np.inf],
)
def test_invalid_signal_values(value):

    signal = np.zeros((4, 100))

    signal[0, 0] = value

    with pytest.raises(ValueError):
        channel_statistics(signal)


def test_statistics_preserve_input():

    signal = make_sine()

    original = signal.copy()

    channel_statistics(signal)

    np.testing.assert_array_equal(
        signal,
        original,
    )


def test_iqr_known_values():

    lower, upper = iqr_bounds(
        [1, 2, 3, 4, 5]
    )

    assert lower == pytest.approx(-1)
    assert upper == pytest.approx(7)


def test_iqr_identical_values():

    lower, upper = iqr_bounds(
        [5, 5, 5, 5]
    )

    assert lower == 5
    assert upper == 5


@pytest.mark.parametrize(
    "values",
    [
        [],
        [1, np.nan],
        [1, np.inf],
    ],
)
def test_invalid_iqr_values(values):

    with pytest.raises(ValueError):
        iqr_bounds(values)


def test_iqr_invalid_multiplier():

    with pytest.raises(ValueError):
        iqr_bounds(
            [1, 2, 3],
            multiplier=-1,
        )


def test_sd_outlier_detection():

    values = [
        1, 10, 10, 10, 10,
        10, 10, 10, 10, 100,
    ]

    table = pd.DataFrame(
        {
            "channel": ["T7"] * len(values),
            "raw_std": values,
            "cleaned_std": values,
        }
    )

    result = flag_sd_outliers(table)

    assert result["raw_low_sd"].sum() == 1
    assert result["raw_high_sd"].sum() == 1

    assert result["cleaned_low_sd"].sum() == 1
    assert result["cleaned_high_sd"].sum() == 1

    assert bool(result.iloc[0]["raw_low_sd"])
    assert bool(result.iloc[-1]["raw_high_sd"])


def test_outliers_assessed_separately_by_channel():

    table = pd.DataFrame(
        {
            "channel": ["T7"] * 10 + ["F8"] * 10,
            "raw_std": [10] * 10 + [100] * 10,
            "cleaned_std": [10] * 10 + [100] * 10,
        }
    )

    result = flag_sd_outliers(table)

    assert not result["raw_low_sd"].any()
    assert not result["raw_high_sd"].any()

    assert not result["cleaned_low_sd"].any()
    assert not result["cleaned_high_sd"].any()


def test_sd_flagging_preserves_input():

    table = pd.DataFrame(
        {
            "channel": ["T7"] * 4,
            "raw_std": [1, 2, 3, 4],
            "cleaned_std": [1, 2, 3, 4],
        }
    )

    original = table.copy(deep=True)

    flag_sd_outliers(table)

    pd.testing.assert_frame_equal(
        table,
        original,
    )


def test_psd_frequency_resolution():

    frequencies, psd = compute_psd(
        make_sine(),
        FS,
    )

    assert frequencies.size == 401

    assert psd.shape == (4, 401)

    assert frequencies[0] == 0

    assert frequencies[-1] == 100

    np.testing.assert_allclose(
        np.diff(frequencies),
        0.25,
    )


def test_psd_detects_known_frequency():

    frequencies, psd = compute_psd(
        make_sine(frequency=10),
        FS,
    )

    peaks = frequencies[
        np.argmax(psd, axis=1)
    ]

    np.testing.assert_allclose(
        peaks,
        10,
    )


def test_psd_rejects_short_signal():

    with pytest.raises(ValueError):
        compute_psd(
            np.zeros((4, 100)),
            FS,
        )


def test_psd_rejects_invalid_frequency():

    with pytest.raises(ValueError):
        compute_psd(
            make_sine(),
            0,
        )


def test_band_power_constant_psd():

    frequencies = np.arange(
        0,
        101,
        0.25,
    )

    psd = np.ones_like(
        frequencies
    ) * 2

    power = band_power(
        frequencies,
        psd,
        8,
        13,
    )

    assert power == pytest.approx(10)


def test_band_power_known_sine():

    frequencies, psd = compute_psd(
        make_sine(
            frequency=10,
            amplitude=2,
        ),
        FS,
    )

    power = band_power(
        frequencies,
        psd,
        8,
        13,
    )

    # Mean-square power of a sine wave is A² / 2.
    np.testing.assert_allclose(
        power,
        2,
        rtol=0.01,
    )


def test_band_power_rejects_invalid_range():

    frequencies, psd = compute_psd(
        make_sine(),
        FS,
    )

    with pytest.raises(ValueError):
        band_power(
            frequencies,
            psd,
            13,
            8,
        )


@pytest.mark.parametrize(
    "numerator,denominator,expected",
    [
        (1, 1, 0),
        (10, 1, 10),
        (1, 10, -10),
        (2, 1, 10 * np.log10(2)),
    ],
)
def test_power_ratio_db(
    numerator,
    denominator,
    expected,
):

    assert power_ratio_db(
        numerator,
        denominator,
    ) == pytest.approx(expected)


@pytest.mark.parametrize(
    "numerator,denominator",
    [
        (0, 1),
        (1, 0),
        (0, 0),
    ],
)
def test_undefined_power_ratio(
    numerator,
    denominator,
):

    assert np.isnan(
        power_ratio_db(
            numerator,
            denominator,
        )
    )


def test_sample_indices(tmp_path):

    path = tmp_path / "recording.csv"

    pd.DataFrame(
        {
            "T7": [1, 2, 3],
        },
        index=[9000, 9001, 9002],
    ).to_csv(path)

    indices = read_sample_indices(path)

    np.testing.assert_array_equal(
        indices,
        [9000, 9001, 9002],
    )


def test_nonconsecutive_sample_indices(tmp_path):

    path = tmp_path / "recording.csv"

    pd.DataFrame(
        {
            "T7": [1, 2, 3],
        },
        index=[9000, 9001, 9003],
    ).to_csv(path)

    with pytest.raises(ValueError):
        read_sample_indices(path)


def test_matching_sample_indices(tmp_path):

    raw_path = tmp_path / "raw.csv"

    filtered_path = tmp_path / "filtered.csv"

    pd.DataFrame(
        {"T7": [1, 2, 3]},
        index=[9000, 9001, 9002],
    ).to_csv(raw_path)

    pd.DataFrame(
        {"T7": [10, 20, 30]},
        index=[9000, 9001, 9002],
    ).to_csv(filtered_path)

    assert verify_sample_alignment(
        raw_path,
        filtered_path,
    ) == 3


def test_mismatched_sample_indices(tmp_path):

    raw_path = tmp_path / "raw.csv"

    filtered_path = tmp_path / "filtered.csv"

    pd.DataFrame(
        {"T7": [1, 2, 3]},
        index=[9000, 9001, 9002],
    ).to_csv(raw_path)

    pd.DataFrame(
        {"T7": [10, 20, 30]},
        index=[9001, 9002, 9003],
    ).to_csv(filtered_path)

    with pytest.raises(
        ValueError,
        match="do not match",
    ):

        verify_sample_alignment(
            raw_path,
            filtered_path,
        )
