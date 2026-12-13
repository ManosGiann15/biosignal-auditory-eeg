"""Tests for the permutation test (task E6): is a score better than luck?"""

import numpy as np
import pandas as pd
from sklearn.dummy import DummyClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline

from src.evaluate.cv import permutation_test, shuffle_labels

CONFIG = {"inner_splits": 3, "n_jobs": 1}
RECORDING = ["subject", "experiment", "session"]


def fake_recordings(n_subjects=6, windows_per_recording=(4, 5, 6)):
    """Three recordings per subject, one per class, of different lengths."""
    table = pd.DataFrame(
        [(subject, experiment, 0)
         for subject in range(1, n_subjects + 1)
         for experiment, n_windows in zip((5, 6, 7), windows_per_recording)
         for _ in range(n_windows)],
        columns=RECORDING)
    return table, (table["experiment"] - 5).to_numpy()


def labels_by_recording(table, y):
    return table.assign(y=y).groupby(RECORDING)["y"]


def run(X, y, table, classifier=None, n_permutations=19, seed=42):
    pipeline = Pipeline([("clf", classifier or LogisticRegression())])
    return permutation_test(X, y, table, pipeline, {}, CONFIG, n_permutations, seed=seed)


# --- the shuffle ---

def test_whole_recordings_are_relabelled_within_subject():
    table, y = fake_recordings(n_subjects=20)
    table = table.sample(frac=1, random_state=0)  # windows must be found by id, not by position
    y = (table["experiment"] - 5).to_numpy()

    shuffled = shuffle_labels(y, table, np.random.default_rng(42))

    # every window of a recording still has one and the same label
    assert (labels_by_recording(table, shuffled).nunique() == 1).all()
    # every subject still has exactly one recording of each class
    per_recording = labels_by_recording(table, shuffled).first()
    for _, labels in per_recording.groupby("subject"):
        assert sorted(labels) == [0, 1, 2]
    # and something did change
    assert (shuffled != y).any()
    assert np.array_equal(y, table["experiment"] - 5)  # the input is left alone


# --- the p-value ---

def test_real_signal_gets_the_smallest_possible_p():
    table, y = fake_recordings()
    X = np.eye(3)[y] * 5  # the features give the answer away

    result, null = run(X, y, table)

    assert list(result.index) == ["recording", "window"]
    assert (result["accuracy"] == 1.0).all()
    assert (result["p_value"] == 1 / 20).all()  # (1 + 0) / (1 + 19)
    assert (result["n_permutations"] == 19).all()
    assert null.shape == (19, 2)


def test_random_features_are_not_significant():
    table, y = fake_recordings()
    X = np.random.default_rng(1).normal(size=(len(y), 4))

    result, _ = run(X, y, table)

    assert (result["p_value"] > 0.05).all()


def test_a_shuffle_that_only_ties_counts_against_us():
    table, y = fake_recordings(windows_per_recording=(4, 4, 4))
    X = np.zeros((len(y), 1))  # a model that always says the same class

    result, _ = run(X, y, table, classifier=DummyClassifier(), n_permutations=5)

    assert (result["p_value"] == 1.0).all()


def test_same_seed_gives_the_same_shuffles():
    table, y = fake_recordings()
    X = np.random.default_rng(1).normal(size=(len(y), 4))

    _, first = run(X, y, table, n_permutations=4)
    _, second = run(X, y, table, n_permutations=4)

    pd.testing.assert_frame_equal(first, second)
