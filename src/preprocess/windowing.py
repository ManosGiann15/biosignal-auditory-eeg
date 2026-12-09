
"""Duration truncation and sliding-window segmentation of EEG recordings."""

import numpy as np

from src.preprocess.pipeline import validate_signal


def truncate_signal(signal, fs, max_duration_s):
    """
    Limit an EEG recording to a maximum duration.

    Parameters
    ----------
    signal : numpy.ndarray
        EEG signal with shape (4, n_samples).
    fs : float
        Sampling frequency in Hz.
    max_duration_s : float
        Maximum retained duration in seconds.

    Returns
    -------
    numpy.ndarray
        Truncated EEG signal with shape (4, n_retained_samples).
    """

    signal = validate_signal(signal, fs)

    if not np.isfinite(max_duration_s) or max_duration_s <= 0:
        raise ValueError(
            "Maximum duration must be finite and positive."
        )

    max_samples = int(np.floor(max_duration_s * fs))

    if max_samples < 1:
        raise ValueError(
            "Maximum duration must contain at least one sample."
        )

    return signal[:, :max_samples].copy()


def sliding_windows(signal, fs, length_s, overlap):
    """
    Divide a continuous EEG signal into complete overlapping windows.

    Parameters
    ----------
    signal : numpy.ndarray
        EEG signal with shape (4, n_samples).
    fs : float
        Sampling frequency in Hz.
    length_s : float
        Window duration in seconds.
    overlap : float
        Fractional overlap in the interval [0, 1).

    Returns
    -------
    numpy.ndarray
        Array with shape
        (n_windows, 4, samples_per_window).

        Returns an empty array if the recording is shorter
        than one complete window.

    Notes
    -----
    Incomplete final windows are discarded.
    No padding is performed.
    The input signal is not modified.
    """

    signal = validate_signal(signal, fs)

    if not np.isfinite(length_s) or length_s <= 0:
        raise ValueError(
            "Window duration must be finite and positive."
        )

    if not np.isfinite(overlap) or not 0 <= overlap < 1:
        raise ValueError(
            "Overlap must satisfy 0 <= overlap < 1."
        )

    window_size = int(round(length_s * fs))

    if window_size < 1:
        raise ValueError(
            "Window duration must contain at least one sample."
        )

    hop_size = int(round(window_size * (1 - overlap)))

    if hop_size < 1:
        raise ValueError(
            "Window stride must contain at least one sample."
        )

    n_channels, n_samples = signal.shape

    if n_samples < window_size:
        return np.empty(
            (0, n_channels, window_size),
            dtype=signal.dtype
        )

    windows = [
        signal[:, start:start + window_size]
        for start in range(
            0,
            n_samples - window_size + 1,
            hop_size
        )
    ]

    return np.stack(windows, axis=0)


def window_recording(signal, fs, config):
    """
    Apply the configured duration cap and windowing settings.

    Parameters
    ----------
    signal : numpy.ndarray
        Preprocessed EEG signal with shape (4, n_samples).
    fs : float
        Sampling frequency of the preprocessed signal.
    config : dict
        Complete project configuration loaded from YAML.

    Returns
    -------
    numpy.ndarray
        EEG windows with shape
        (n_windows, 4, samples_per_window).
    """

    truncated = truncate_signal(
        signal,
        fs,
        config["preprocess"]["max_duration_s"]
    )

    windows = sliding_windows(
        truncated,
        fs,
        config["window"]["length_s"],
        config["window"]["overlap"]
    )

    return windows
