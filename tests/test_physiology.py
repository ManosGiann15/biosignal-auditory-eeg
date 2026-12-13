"""Tests for F8: physiological sanity check."""

import numpy as np
import pandas as pd

from scripts.check_physiology import alpha_check, narrow_peaks, raw_spectrum
from src.features.spectral import CHANNELS


def test_alpha_rise_is_counted():
    rows = []
    for subject in (1, 2, 3):
        for experiment in (1, 2):
            row = {"subject": subject, "experiment": experiment}
            for channel in CHANNELS:
                # subjects 1 and 2 gain alpha with eyes closed, subject 3 loses it
                value = experiment if subject < 3 else -experiment
                row[f"abspower__{channel}__alpha"] = value
                row[f"relpower__{channel}__alpha"] = 0.1 * value
            rows.append(row)

    result = alpha_check(pd.DataFrame(rows))

    assert (result["subjects_higher_closed"] == 2).all()
    assert (result["subjects"] == 3).all()


def test_interference_tone_is_found():
    t = np.arange(120 * 200) / 200
    noise = np.random.default_rng(0).standard_normal(len(t))
    signal = np.tile(noise + 3 * np.sin(2 * np.pi * 70 * t), (4, 1))

    frequencies, psd_db = raw_spectrum(signal, 200)
    peaks = frequencies[narrow_peaks(frequencies, psd_db[0])]

    assert 70.0 in peaks
    assert np.all(np.abs(peaks - 70) <= 0.5)
