
"""Tests for D9 report-ready preprocessing figures."""

import numpy as np
import pytest
import yaml

from scripts import visualize_d9 as d9

import matplotlib.pyplot as plt

from src.figure_style import save_figure


@pytest.fixture
def synthetic_signal():
    """Deterministic EEG-like signal with 50 Hz interference."""

    fs = 200
    time = np.arange(16 * fs) / fs

    signal = (
        1200.0
        + 10.0 * np.sin(2 * np.pi * 10 * time)
        + 3.0 * np.sin(2 * np.pi * 20 * time)
        + 5.0 * np.sin(2 * np.pi * 50 * time)
    )

    return time, signal, fs


@pytest.fixture(autouse=True)
def close_figures():
    """Close figures created by each individual test."""

    existing = set(plt.get_fignums())

    yield

    for number in set(plt.get_fignums()) - existing:
        plt.close(number)


def test_display_interval(synthetic_signal):
    """The displayed excerpt contains exactly four seconds."""

    _, signal, fs = synthetic_signal

    time, segment = d9.display_interval(signal, fs)

    assert len(time) == 800
    assert len(segment) == 800

    assert time[0] == pytest.approx(10.0)
    assert time[-1] == pytest.approx(13.995)

    np.testing.assert_array_equal(
        segment,
        signal[2000:2800],
    )


def test_display_interval_rejects_short_recording():
    """A recording shorter than the display interval is rejected."""

    signal = np.zeros(2000)

    with pytest.raises(ValueError, match="too short"):
        d9.display_interval(signal, 200)


def test_raw_vs_filtered_figure(synthetic_signal):
    """Both EEG panels contain the correct signal samples."""

    _, raw, fs = synthetic_signal

    filtered = raw - 1200.0

    fig = d9.plot_raw_vs_filtered(
        raw,
        filtered,
        fs,
    )

    assert len(fig.axes) == 2

    np.testing.assert_array_equal(
        fig.axes[0].lines[0].get_ydata(),
        raw[2000:2800],
    )

    np.testing.assert_array_equal(
        fig.axes[1].lines[0].get_ydata(),
        filtered[2000:2800],
    )

    assert fig.axes[1].get_xlabel() == "Time (s)"

    assert fig.axes[0].get_ylabel() == "Amplitude (µV)"
    assert fig.axes[1].get_ylabel() == "Amplitude (µV)"


def test_calculate_psd_frequency_peak():
    """Welch PSD correctly identifies a known 10 Hz signal."""

    fs = 200

    time = np.arange(16 * fs) / fs

    signal = np.sin(2 * np.pi * 10 * time)

    frequencies, psd = d9.calculate_psd(signal, fs)

    assert len(frequencies) == 401
    assert frequencies[0] == 0
    assert frequencies[-1] == 100

    assert frequencies[np.argmax(psd)] == pytest.approx(10.0)

    assert np.isfinite(psd).all()
    assert np.all(psd >= 0)


def test_psd_figure_attenuation(synthetic_signal):
    """A known tenfold amplitude reduction gives 20 dB."""

    _, raw, fs = synthetic_signal

    filtered = raw / 10

    config = {
        "preprocess": {
            "bandpass_hz": [1, 45],
            "notch_hz": 50,
        }
    }

    fig = d9.plot_psd(
        raw,
        filtered,
        fs,
        config,
    )

    assert len(fig.axes) == 1

    ax = fig.axes[0]

    assert ax.get_yscale() == "log"
    assert ax.get_xlabel() == "Frequency (Hz)"
    assert ax.get_ylabel() == "PSD (µV²/Hz)"

    labels = [text.get_text() for text in ax.texts]

    assert any("20.00 dB" in label for label in labels)


def test_emd_figure_displays_all_components():
    """The EMD figure includes every IMF and the residue."""

    fs = 200

    time = np.arange(16 * fs) / fs

    imfs = np.array([
        np.sin(2 * np.pi * frequency * time)
        for frequency in [30, 20, 10, 5]
    ])

    residue = np.full(time.shape, 0.5)

    filtered = imfs.sum(axis=0) + residue

    fig = d9.plot_emd(
        filtered,
        imfs,
        residue,
        fs,
    )

    # Input + four IMFs + residue.
    assert len(fig.axes) == 6

    titles = [
        ax.get_title(loc="left")
        for ax in fig.axes
    ]

    assert titles[0] == "Filtered EEG input"

    for i in range(1, 5):
        assert f"IMF {i}" in titles

    assert "Residue" in titles

    np.testing.assert_allclose(
        fig.axes[0].lines[0].get_ydata(),
        filtered[2000:2800],
    )

    residue_ax = next(
        ax for ax in fig.axes
        if ax.get_title(loc="left") == "Residue"
    )

    np.testing.assert_array_equal(
        residue_ax.lines[0].get_ydata(),
        residue[2000:2800],
    )


def test_d9_end_to_end(
    synthetic_signal,
    monkeypatch,
    tmp_path,
):
    """Generate all three figures in both report formats."""

    _, signal, _ = synthetic_signal

    raw = np.tile(signal, (4, 1))

    original = raw.copy()

    config_before = d9.CONFIG_PATH.read_bytes()

    monkeypatch.setattr(
        d9,
        "load_signal",
        lambda path: raw,
    )

    def save_to_temp(
        fig,
        name,
        folder=None,
        formats=("png",),
        close=True,
    ):
        return save_figure(
            fig,
            name,
            folder=tmp_path,
            formats=formats,
            close=close,
        )

    monkeypatch.setattr(
        d9,
        "save_figure",
        save_to_temp,
    )

    with plt.rc_context():
        d9.main()

    expected_names = [
        "01_raw_vs_filtered",
        "02_power_spectral_density",
        "03_emd_decomposition",
    ]

    expected_files = {
        f"{name}.{extension}"
        for name in expected_names
        for extension in ("png", "pdf")
    }

    actual_files = {
        path.name
        for path in tmp_path.iterdir()
    }

    assert actual_files == expected_files

    for name in expected_names:

        png = tmp_path / f"{name}.png"
        pdf = tmp_path / f"{name}.pdf"

        assert png.stat().st_size > 1000
        assert pdf.stat().st_size > 1000

        assert png.read_bytes().startswith(
            b"\x89PNG\r\n\x1a\n"
        )

        assert pdf.read_bytes().startswith(b"%PDF-")

    # The visualization pipeline must not mutate
    # either its input EEG or the default configuration.
    np.testing.assert_array_equal(raw, original)

    assert d9.CONFIG_PATH.read_bytes() == config_before
