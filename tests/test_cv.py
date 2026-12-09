"""Tests for E1: every split, outer and inner, must be by subject."""

import numpy as np
import pandas as pd
import pytest
from sklearn.feature_selection import SelectKBest
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GroupKFold, KFold, LeaveOneGroupOut
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from src.evaluate.cv import check_subject_split, run_nested_cv

CONFIG = {"inner_splits": 5, "n_jobs": 1}
PARAM_GRID = {"select__k": [2, 3]}


def fake_data(n_classes=2, n_subjects=20, n_windows=6, n_features=5):
    """Random features, one row per window; every subject has every class."""
    rng = np.random.default_rng(42)
    groups = np.repeat(np.arange(1, n_subjects + 1), n_windows)
    y = np.tile(np.arange(n_windows) % n_classes, n_subjects)
    X = rng.normal(size=(len(y), n_features))
    return X, y, groups


def make_pipeline():
    return Pipeline([
        ("scale", StandardScaler()),
        ("select", SelectKBest(k=3)),
        ("clf", LogisticRegression()),
    ])


def window_shuffle():
    """The forbidden split: shuffles windows and ignores who they came from."""
    return KFold(n_splits=5, shuffle=True, random_state=42)


def run(X, y, groups, **kwargs):
    return run_nested_cv(X, y, groups, make_pipeline(), PARAM_GRID, CONFIG, **kwargs)


class SpyGroupKFold(GroupKFold):
    """GroupKFold that remembers which subjects it was asked to split."""

    def __init__(self, n_splits=5):
        super().__init__(n_splits=n_splits)
        self.seen = []

    def split(self, X, y=None, groups=None):
        if groups is not None:
            self.seen.append(frozenset(np.asarray(groups).tolist()))
        return super().split(X, y, groups)


# --- the leak check ---

@pytest.mark.parametrize("splitter", [LeaveOneGroupOut(), GroupKFold(n_splits=5)])
def test_subject_wise_split_passes(splitter):
    X, y, groups = fake_data()
    for train_idx, test_idx in splitter.split(X, y, groups):
        check_subject_split(groups, train_idx, test_idx)


def test_window_shuffled_split_is_caught():
    X, y, groups = fake_data()
    train_idx, test_idx = next(window_shuffle().split(X))
    with pytest.raises(ValueError, match="overlap"):
        check_subject_split(groups, train_idx, test_idx)


def test_one_shared_subject_is_caught():
    _, _, groups = fake_data()
    last = np.flatnonzero(groups == 20)
    train_idx = np.append(np.flatnonzero(groups != 20), last[0])
    with pytest.raises(ValueError, match="overlap"):
        check_subject_split(groups, train_idx, last[1:])


def test_pandas_groups_are_read_by_position():
    # By position both sides hold subjects 1 and 2; by index label they look clean
    groups = pd.Series([1, 2, 1, 2], index=[0, 2, 1, 3])
    with pytest.raises(ValueError, match="overlap"):
        check_subject_split(groups, [0, 1], [2, 3])


# --- nested cross-validation ---

def test_pandas_input_with_shuffled_index():
    X, y, groups = fake_data()
    index = np.random.default_rng(0).permutation(len(y))

    out = run(pd.DataFrame(X, index=index), pd.Series(y, index=index),
              pd.Series(groups, index=index))

    assert np.array_equal(out["subject"], groups)
    assert np.array_equal(out["y_true"], y)


def test_one_prediction_per_row_in_input_order():
    X, y, groups = fake_data()
    order = np.random.default_rng(0).permutation(len(y))
    X, y, groups = X[order], y[order], groups[order]

    out = run(X, y, groups)

    assert list(out.columns) == ["subject", "y_true", "y_pred", "score_0", "score_1"]
    assert np.array_equal(out["subject"], groups)
    assert np.array_equal(out["y_true"], y)
    assert out["y_pred"].isin([0, 1]).all()
    assert np.allclose(out["score_0"] + out["score_1"], 1)


def test_held_out_subject_never_reaches_inner_cv():
    X, y, groups = fake_data()
    spy = SpyGroupKFold()

    run(X, y, groups, inner=spy)

    # 20 different training sets of 19 subjects: each subject left out once
    assert len(set(spy.seen)) == 20
    assert all(len(subjects) == 19 for subjects in spy.seen)


def test_window_shuffled_outer_split_is_caught():
    X, y, groups = fake_data()
    with pytest.raises(ValueError, match="overlap"):
        run(X, y, groups, outer=window_shuffle())


def test_window_shuffled_inner_split_is_caught():
    X, y, groups = fake_data()
    with pytest.raises(ValueError, match="overlap"):
        run(X, y, groups, inner=window_shuffle())


def test_three_classes_add_score_2():
    X, y, groups = fake_data(n_classes=3)

    out = run(X, y, groups)

    assert list(out.columns)[-3:] == ["score_0", "score_1", "score_2"]
    assert np.allclose(out[["score_0", "score_1", "score_2"]].sum(axis=1), 1)
