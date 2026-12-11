
"""Preprocessing functions for four-channel EEG recordings."""

from fractions import Fraction

import numpy as np
from scipy import signal as sp_signal


def validate_signal(signal, fs):
    """Validate the structure and values of an EEG signal."""

    signal = np.asarray(signal, dtype=np.float64)

    if signal.ndim != 2:
        raise ValueError("EEG signal must be a two-dimensional array.")

    if signal.shape[0] != 4:
        raise ValueError("EEG signal must contain exactly four channels.")

    if signal.shape[1] < 2:
        raise ValueError("EEG signal must contain at least two samples.")

    if not np.isfinite(signal).all():
        raise ValueError("EEG signal contains NaN or infinite values.")

    if not np.isfinite(fs) or fs <= 0:
        raise ValueError("Sampling frequency must be positive and finite.")

    return signal


def resample_signal(signal, fs, target_fs):
    """Resample an EEG signal when its sampling frequency differs."""

    if not np.isfinite(target_fs) or target_fs <= 0:
        raise ValueError("Target sampling frequency must be positive.")

    if fs == target_fs:
        return signal.copy(), fs

    ratio = Fraction(str(target_fs)) / Fraction(str(fs))

    resampled = sp_signal.resample_poly(
        signal,
        up=ratio.numerator,
        down=ratio.denominator,
        axis=-1,
    )

    return resampled, target_fs


def detrend_signal(signal):
    """Remove the fitted linear trend from every EEG channel."""

    return sp_signal.detrend(
        signal,
        axis=-1,
        type="linear",
    )


def notch_filter(signal, fs, notch_hz, quality_factor):
    """Attenuate electrical mains interference."""

    if not 0 < notch_hz < fs / 2:
        raise ValueError("Notch frequency must be below Nyquist.")

    if not np.isfinite(quality_factor) or quality_factor <= 0:
        raise ValueError("Notch quality factor must be positive.")

    b, a = sp_signal.iirnotch(
        w0=notch_hz,
        Q=quality_factor,
        fs=fs,
    )

    sos = sp_signal.tf2sos(b, a)

    return sp_signal.sosfiltfilt(
        sos,
        signal,
        axis=-1,
    )


def bandpass_filter(signal, fs, low_hz, high_hz, order):
    """Apply a zero-phase Butterworth bandpass filter."""

    if not 0 < low_hz < high_hz < fs / 2:
        raise ValueError("Invalid bandpass frequency range.")

    if not isinstance(order, int) or order < 1:
        raise ValueError("Filter order must be a positive integer.")

    sos = sp_signal.butter(
        N=order,
        Wn=[low_hz, high_hz],
        btype="bandpass",
        fs=fs,
        output="sos",
    )

    return sp_signal.sosfiltfilt(
        sos,
        signal,
        axis=-1,
    )


def preprocess(signal, fs, config):
    """Preprocess one EEG recording using the project configuration.

    Optional empirical mode decomposition is applied independently
    to each channel after conventional filtering when enabled.
    IMF removal follows the configured zero-based indices.
    The EMD residue is always preserved.

    Parameters
    ----------
    signal : numpy.ndarray
        EEG signal with shape (4, n_samples).
        Channel order: T7, F8, Cz, P4.

    fs : float
        Original sampling frequency in Hz.

    config : dict
        Project configuration loaded from default.yaml.

    Returns
    -------
    cleaned : numpy.ndarray
        Preprocessed EEG signal.

    new_fs : float
        Output sampling frequency in Hz.
    """

    signal = validate_signal(signal, fs)

    settings = config["preprocess"]

    target_fs = settings["target_fs"]
    notch_hz = settings["notch_hz"]
    notch_q = settings["notch_q"]
    low_hz, high_hz = settings["bandpass_hz"]
    filter_order = settings["filter_order"]

    emd_settings = settings["emd"]
    emd_enabled = emd_settings["enabled"]

    if not isinstance(emd_enabled, bool):
        raise ValueError(
            "EMD enabled setting must be a Boolean."
        )

    if fs / 2 <= high_hz:
        raise ValueError(
            "Original sampling frequency is too low "
            "for the requested bandpass."
        )

    cleaned, new_fs = resample_signal(
        signal,
        fs,
        target_fs,
    )

    cleaned = detrend_signal(cleaned)

    cleaned = notch_filter(
        cleaned,
        new_fs,
        notch_hz,
        notch_q,
    )

    cleaned = bandpass_filter(
        cleaned,
        new_fs,
        low_hz,
        high_hz,
        filter_order,
    )

    # Optional D7 empirical mode decomposition.
    # Preserve the existing D3 output when EMD is disabled.
    if emd_enabled:
        from src.preprocess.emd import apply_emd

        cleaned = apply_emd(
            cleaned,
            emd_settings["drop_imfs"],
        )

    cleaned = validate_signal(cleaned, new_fs)

    return cleaned, new_fs
