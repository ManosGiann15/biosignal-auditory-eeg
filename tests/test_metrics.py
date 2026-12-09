"""Tests for E2: metrics (INTERFACES B6) and recording-level majority vote."""

import numpy as np
import pandas as pd
import pytest

from src.evaluate.metrics import compute_metrics, majority_vote, per_subject_metrics


def from_confusion(matrix):
    """Labels that give this confusion matrix (rows = true, columns = predicted)."""
    y_true, y_pred = [], []
    for true, row in enumerate(matrix):
        for pred, count in enumerate(row):
            y_true += [true] * count
            y_pred += [pred] * count
    return y_true, y_pred


def recording(y_pred, scores, subject=1, experiment=5, session=0, y_true=0):
    """Predictions for the windows of one recording, one list of scores per window."""
    table = pd.DataFrame(scores, columns=[f"score_{c}" for c in range(len(scores[0]))])
    table.insert(0, "y_pred", y_pred)
    table.insert(0, "y_true", y_true)
    table.insert(0, "window", range(len(y_pred)))
    table.insert(0, "session", session)
    table.insert(0, "experiment", experiment)
    table.insert(0, "subject", subject)
    return table


# --- metrics ---

def test_binary_matches_hand_computed():
    # class 0: 3 right, 2 wrong. class 1: 4 right, 1 wrong.
    y_true, y_pred = from_confusion([[3, 2],
                                     [1, 4]])

    got = compute_metrics(y_true, y_pred, n_classes=2)

    assert got == pytest.approx({
        "accuracy": 7 / 10,
        "sensitivity": 4 / 5,    # share of class 1 found
        "specificity": 3 / 5,    # share of class 0 found
        "f1": 8 / 11,            # 2*4 / (2*4 + 2 + 1), class 1 only
    })


def test_three_classes_match_hand_computed():
    y_true, y_pred = from_confusion([[3, 1, 0],
                                     [0, 2, 2],
                                     [1, 0, 1]])

    got = compute_metrics(y_true, y_pred, n_classes=3)

    assert got == pytest.approx({
        "accuracy": 6 / 10,      # plain share correct, so chance is 1/3
        "sensitivity": (3 / 4 + 2 / 4 + 1 / 2) / 3,
        "specificity": (5 / 6 + 5 / 6 + 6 / 8) / 3,
        "f1": (6 / 8 + 4 / 7 + 2 / 5) / 3,
    })


def test_class_never_predicted_scores_zero():
    y_true, y_pred = from_confusion([[4, 0],
                                     [4, 0]])

    got = compute_metrics(y_true, y_pred, n_classes=2)

    assert got["sensitivity"] == 0
    assert got["f1"] == 0


def test_missing_true_class_is_rejected():
    # a silent NaN would be skipped by the mean across subjects
    with pytest.raises(ValueError, match="class"):
        compute_metrics([0, 0, 1], [0, 1, 2], n_classes=3)


# --- majority vote ---

def test_most_windows_win_even_if_less_confident():
    table = recording([0, 0, 1], [[0.51, 0.49], [0.51, 0.49], [0.01, 0.99]])

    assert majority_vote(table)["y_pred"].tolist() == [0]


def test_tie_goes_to_the_more_confident_class():
    table = recording([0, 1], [[0.6, 0.4], [0.1, 0.9]])

    assert majority_vote(table)["y_pred"].tolist() == [1]


def test_tie_ignores_confidence_of_classes_outside_the_tie():
    # classes 0 and 1 tie on votes; class 2 has the highest mean score but no votes
    table = recording([0, 1], [[0.40, 0.15, 0.45], [0.10, 0.45, 0.45]])

    assert majority_vote(table)["y_pred"].tolist() == [1]


def test_each_recording_votes_separately():
    first = [[0.9, 0.1]] * 3
    second = [[0.1, 0.9]] * 3
    table = pd.concat([
        recording([0, 0, 0], first, subject=1, experiment=1, session=1, y_true=0),
        recording([1, 1, 1], second, subject=1, experiment=1, session=3, y_true=1),
        recording([1, 1, 1], second, subject=2, experiment=1, session=1, y_true=0),
    ])

    got = majority_vote(table)

    assert got[["subject", "experiment", "session"]].values.tolist() == [
        [1, 1, 1], [1, 1, 3], [2, 1, 1]]
    assert got["y_true"].tolist() == [0, 1, 0]
    assert got["y_pred"].tolist() == [0, 1, 1]


# --- per-subject table ---

def test_per_subject_table_has_both_levels():
    right_0, right_1 = [[0.9, 0.1]] * 3, [[0.1, 0.9]] * 3
    table = pd.concat([
        # subject 1: one window wrong, both recordings still right after voting
        recording([0, 0, 1], right_0, subject=1, experiment=5, y_true=0),
        recording([1, 1, 1], right_1, subject=1, experiment=8, y_true=1),
        # subject 2: everything predicted as class 0
        recording([0, 0, 0], right_0, subject=2, experiment=5, y_true=0),
        recording([0, 0, 0], right_0, subject=2, experiment=8, y_true=1),
    ])

    got = per_subject_metrics(table)

    assert list(got.columns) == [
        "level", "subject", "accuracy", "sensitivity", "specificity", "f1"]
    assert got[["level", "subject"]].values.tolist() == [
        ["window", 1], ["window", 2], ["recording", 1], ["recording", 2]]
    assert np.allclose(got["accuracy"], [5 / 6, 0.5, 1.0, 0.5])
