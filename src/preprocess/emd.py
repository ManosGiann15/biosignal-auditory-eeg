
"""Optional per-channel empirical mode decomposition for EEG.

IMF removal is configurable and always preserves the residue.
First-IMF removal is an experimental ablation, not a confirmed
physiological artifact-removal method.
"""

from numbers import Integral

import numpy as np
from PyEMD import EMD


N_CHANNELS = 4


def _as_finite_array(values, name):
    """Convert real numerical values to a finite float64 array."""
    array = np.asarray(values)

    if not np.issubdtype(array.dtype, np.number):
        raise ValueError(f"{name} must contain numerical values.")
    if np.iscomplexobj(array):
        raise ValueError(f"{name} must contain real values.")

    array = np.asarray(array, dtype=np.float64)

    if not np.isfinite(array).all():
        raise ValueError(f"{name} contains NaN or infinite values.")

    return array


def _validate_channel(channel):
    """Validate a one-dimensional EEG channel."""
    channel = _as_finite_array(channel, "EEG channel")

    if channel.ndim != 1:
        raise ValueError("EEG channel must be a one-dimensional array.")
    if channel.size < 2:
        raise ValueError("EEG channel must contain at least two samples.")

    return channel


def _validate_drop_imfs(drop_imfs):
    """Return unique, non-negative integer IMF indices."""
    if isinstance(drop_imfs, (str, bytes)):
        raise ValueError("drop_imfs must be a collection of integer indices.")

    try:
        indices = tuple(drop_imfs)
    except TypeError as exc:
        raise ValueError(
            "drop_imfs must be a collection of integer indices."
        ) from exc

    for index in indices:
        if isinstance(index, (bool, np.bool_)):
            raise ValueError("IMF indices must be integers, not Boolean values.")
        if not isinstance(index, Integral):
            raise ValueError("IMF indices must be integers.")
        if index < 0:
            raise ValueError("IMF indices must be non-negative.")

    if len(set(indices)) != len(indices):
        raise ValueError("drop_imfs contains duplicate indices.")

    return tuple(int(index) for index in indices)


def decompose_channel(channel):
    """Return IMFs (n_imfs, n_samples) and residue (n_samples,).

    Constant and monotonic signals are returned entirely as residue.
    The input channel is not modified.
    """
    channel = _validate_channel(channel)
    n_samples = channel.size

    # Signals without oscillatory extrema do not require sifting.
    differences = np.diff(channel)

    if np.all(differences >= 0.0) or np.all(differences <= 0.0):
        return np.empty((0, n_samples), dtype=np.float64), channel.copy()

    decomposer = EMD()
    decomposer.emd(channel.copy())
    imfs, residue = decomposer.get_imfs_and_residue()

    imfs = _as_finite_array(imfs, "Extracted IMFs")
    residue = _as_finite_array(residue, "EMD residue")

    if imfs.size == 0:
        imfs = np.empty((0, n_samples), dtype=np.float64)

    if imfs.ndim != 2:
        raise ValueError("EMD must return a two-dimensional IMF array.")
    if imfs.shape[1] != n_samples:
        raise ValueError("Extracted IMFs do not match the input signal length.")
    if residue.shape != (n_samples,):
        raise ValueError("EMD residue does not match the input signal length.")

    return imfs.copy(), residue.copy()


def reconstruct_channel(imfs, residue, drop_imfs):
    """Reconstruct a channel excluding selected zero-based IMF indices.

    Unavailable indices are ignored. The residue is always retained,
    and the input arrays are not modified.
    """
    imfs = _as_finite_array(imfs, "IMFs")
    residue = _validate_channel(residue)
    drop_imfs = _validate_drop_imfs(drop_imfs)

    if imfs.ndim != 2:
        raise ValueError("IMFs must be a two-dimensional array.")
    if imfs.shape[1] != residue.size:
        raise ValueError("IMFs and residue must have the same sample length.")

    n_imfs = imfs.shape[0]
    keep_mask = np.ones(n_imfs, dtype=bool)

    for index in drop_imfs:
        if index < n_imfs:
            keep_mask[index] = False

    reconstructed = residue.copy()

    with np.errstate(over="ignore", invalid="ignore"):
        if np.any(keep_mask):
            reconstructed += np.sum(
                imfs[keep_mask], axis=0, dtype=np.float64
            )

    if not np.isfinite(reconstructed).all():
        raise ValueError("EMD reconstruction contains NaN or infinite values.")

    return reconstructed


def apply_emd(signal, drop_imfs):
    """Apply EMD independently to a (4, n_samples) EEG signal.

    Preserves the input shape, channel order (T7, F8, Cz, P4),
    sampling frequency and original input values.
    """
    signal = _as_finite_array(signal, "EEG signal")

    if signal.ndim != 2:
        raise ValueError("EEG signal must be a two-dimensional array.")
    if signal.shape[0] != N_CHANNELS:
        raise ValueError("EEG signal must contain exactly four channels.")
    if signal.shape[1] < 2:
        raise ValueError("EEG signal must contain at least two samples.")

    drop_imfs = _validate_drop_imfs(drop_imfs)
    cleaned = np.empty_like(signal, dtype=np.float64)

    for channel_index in range(N_CHANNELS):
        imfs, residue = decompose_channel(signal[channel_index])
        cleaned[channel_index] = reconstruct_channel(imfs, residue, drop_imfs)

    if not np.isfinite(cleaned).all():
        raise ValueError("EMD output contains NaN or infinite values.")

    return cleaned
