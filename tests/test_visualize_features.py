"""Tests for F10: figures of band power and connectivity."""

import matplotlib

matplotlib.use("Agg")

import numpy as np
import pandas as pd

from scripts.visualize_features import (
    BANDS,
    connectivity_matrix,
    make_figures,
    subject_means,
)
from src.features.connectivity import PAIR_NAMES
from src.features.spectral import CHANNELS

FEATURES = (
    [f"{f}__{c}__{b}" for f in ("abspower", "relpower") for c in CHANNELS for b in BANDS]
    + [f"{f}__{p}__{b}" for f in ("coh", "plv", "wpli") for p in PAIR_NAMES for b in BANDS]
)


def make_table():
    """3 subjects, all experiments (rest has 3 sessions), 2 windows each."""
    rng = np.random.default_rng(0)
    rows = []

    for subject in (1, 2, 3):
        recordings = [(1, s) for s in (1, 2, 3)] + [(2, s) for s in (1, 2, 3)]
        recordings += [(e, 0) for e in range(5, 11)]

        for experiment, session in recordings:
            for window in range(2):
                rows.append({
                    "subject": subject, "experiment": experiment, "condition": "x",
                    "session": session, "window": window,
                    **dict(zip(FEATURES, rng.uniform(0, 1, len(FEATURES)))),
                })

    return pd.DataFrame(rows)


def test_each_recording_counts_once():
    table = make_table()

    # rest session 1 of subject 1 gets a huge value: with 3 sessions it adds a third
    mask = (table["subject"] == 1) & (table["experiment"] == 1) & (table["session"] == 1)
    table.loc[mask, "relpower__T7__alpha"] = 301.0
    table.loc[~mask & (table["subject"] == 1) & (table["experiment"] == 1),
              "relpower__T7__alpha"] = 0.0

    means = subject_means(table)

    assert means.loc[(1, 1), "relpower__T7__alpha"] == 301.0 / 3
    assert len(means) == 3 * 8


def test_connectivity_matrix_is_symmetric_with_empty_diagonal():
    means = subject_means(make_table())
    matrix = connectivity_matrix(means, "plv", "alpha", "native")

    assert matrix.shape == (4, 4)
    assert np.isnan(np.diag(matrix)).all()
    assert np.allclose(matrix, matrix.T, equal_nan=True)


def test_connectivity_matrix_value():
    table = make_table()
    column = "coh__F8-Cz__theta"

    # native song: experiments 5 (in-ear) and 8 (bone)
    table.loc[table["experiment"] == 5, column] = 0.2
    table.loc[table["experiment"] == 8, column] = 0.4

    matrix = connectivity_matrix(subject_means(table), "coh", "theta", "native")
    f8, cz = CHANNELS.index("F8"), CHANNELS.index("Cz")

    assert matrix[f8, cz] == matrix[cz, f8]
    assert np.isclose(matrix[f8, cz], 0.3)


def test_all_figures_are_saved(tmp_path):
    paths = make_figures(make_table(), folder=tmp_path)
    names = {p.name for p in paths}

    assert names == {
        "band_relpower.png", "band_abspower.png",
        "connectivity_coh.png", "connectivity_plv.png", "connectivity_wpli.png",
    }
    assert all(p.stat().st_size > 10_000 for p in paths)
