"""Tests for M7: permutation importance on the held-out subject."""

import numpy as np

from src.importance import held_out_importance, rank_features
from src.models.pipeline import build

CV = {"inner_splits": 3, "n_jobs": 1}
CONFIG = {"seed": 42, "models": {"logreg": {"k": ["all"], "C": [1.0]}}}


def stub_data(n_subjects=8, n_windows=20, n_features=6, planted=3, seed=0):
    """Random features, except one ('planted') that carries the class label."""
    rng = np.random.default_rng(seed)
    X, y, groups = [], [], []
    for subject in range(n_subjects):
        for label in (0, 1):
            block = rng.normal(size=(n_windows, n_features))
            block[:, planted] += 2.0 * label
            X.append(block)
            y += [label] * n_windows
            groups += [subject] * n_windows
    return np.vstack(X), np.array(y), np.array(groups)


def test_planted_feature_ranks_first():
    X, y, groups = stub_data()
    pipeline, grid = build("logreg", CONFIG)
    importance = held_out_importance(X, y, groups, pipeline, grid, CV, n_repeats=5)

    names = [f"f{j}" for j in range(X.shape[1])]
    ranked = rank_features(importance, names, top_n=1)
    assert ranked.index[0] == "f3"
    assert ranked.loc["f3", "median"] > 0.2      # shuffling it costs a lot of accuracy
    assert ranked.loc["f3", "top_share"] == 1.0  # first for every left-out subject


def test_one_row_per_subject_and_feature():
    X, y, groups = stub_data(n_subjects=4, n_features=3, planted=1)
    pipeline, grid = build("logreg", CONFIG)
    importance = held_out_importance(X, y, groups, pipeline, grid, CV, n_repeats=2)

    assert len(importance) == 4 * 3
    assert set(importance["subject"]) == {0, 1, 2, 3}
    # baseline is the same for every feature of a subject
    assert importance.groupby("subject")["baseline"].nunique().eq(1).all()