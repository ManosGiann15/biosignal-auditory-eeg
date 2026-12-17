"""Tests for the evaluation part (CS-2): splits, model, metrics and experiment run."""

from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import yaml
from sklearn.feature_selection import SelectKBest
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GroupKFold, KFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from scripts.run_e5 import run_all
from src.evaluate.cv import check_subject_split, run_nested_cv
from src.evaluate.experiment import run_experiment, select_problem
from src.evaluate.metrics import compute_metrics, majority_vote, per_subject_metrics
from src.models.pipeline import build


# ======================================================================
# 1. Splits by subject (E1)
# ======================================================================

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


# ======================================================================
# 2. Metrics and majority vote (E2)
# ======================================================================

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


# ======================================================================
# 3. Model and experiment run (E3)
# ======================================================================

def fake_config(results_dir):
    return {
        "seed": 42,
        "paths": {"results": str(results_dir)},
        "cv": {"inner_splits": 3, "n_jobs": 1},
        "features": {"rest_normalise": False, "rest_experiments": [1, 2]},
        "models": {
            "logreg": {"k": [2, "all"], "C": [1.0]},
            "lda": {"k": [2, "all"], "shrinkage": ["auto"]},
            "svm": {"k": ["all"], "C": [1.0], "gamma": ["scale"]},
            "rf": {"k": ["all"], "n_estimators": [20], "max_depth": [None],
                   "min_samples_leaf": [1]},
            "knn": {"k": ["all"], "n_neighbors": [5], "weights": ["uniform"]},
        },
    }


def fake_table():
    """6 subjects, all recordings, 3 windows each, random features."""
    recordings = [(e, s) for e in (1, 2) for s in (1, 2, 3)]
    recordings += [(e, 0) for e in range(5, 11)]
    table = pd.DataFrame(
        [(subject, e, "x", s, w)
         for subject in range(1, 7) for e, s in recordings for w in range(3)],
        columns=["subject", "experiment", "condition", "session", "window"])

    rng = np.random.default_rng(42)
    for name in ["abspower__T7__alpha", "relpower__T7__alpha",
                 "hjorth__T7__activity"]:
        table[name] = rng.normal(size=len(table))
    return table


@pytest.mark.parametrize("problem, classes_by_recording", [
    ("a", {(5, 0): 0, (6, 0): 0, (7, 0): 0, (8, 0): 1, (9, 0): 1, (10, 0): 1}),
    ("b", {(5, 0): 0, (6, 0): 1, (7, 0): 2}),
    ("c", {(8, 0): 0, (9, 0): 1, (10, 0): 2}),
    ("control", {(1, 1): 0, (1, 2): 0, (1, 3): 0,
                 (2, 1): 1, (2, 2): 1, (2, 3): 1}),
    ("drift", {(1, 1): 0, (1, 3): 1}),
])
def test_problem_uses_the_right_recordings_and_labels(problem, classes_by_recording):
    rows, y = select_problem(fake_table(), problem)

    got = dict(zip(zip(rows["experiment"], rows["session"]), y))
    assert got == classes_by_recording


def test_scaling_and_selection_are_pipeline_steps():
    pipeline, grid = build("logreg", fake_config("unused"))

    assert [name for name, _ in pipeline.steps] == ["scale", "select", "clf"]
    assert grid == {"select__k": [2, "all"], "clf__C": [1.0]}


def test_run_writes_the_three_files(tmp_path):
    config = fake_config(tmp_path)

    run_experiment(fake_table(), "b", "bandpower", "logreg", config)
    run_experiment(fake_table(), "b", "bandpower", "logreg", config)  # rerun

    name = "b__bandpower__logreg__none"
    predictions = pd.read_csv(tmp_path / "predictions" / f"{name}.csv")
    assert list(predictions.columns) == [
        "subject", "experiment", "session", "window",
        "y_true", "y_pred", "score_0", "score_1", "score_2"]
    assert len(predictions) == 6 * 3 * 3

    scores = pd.read_csv(tmp_path / f"{name}.csv")
    assert len(scores) == 2 * 6  # two levels, six subjects
    pd.testing.assert_frame_equal(scores, per_subject_metrics(predictions))

    summary = pd.read_csv(tmp_path / "summary.csv")
    assert list(summary.columns[:10]) == [
        "run", "problem", "features", "model", "norm", "tag", "level",
        "chance", "n_permutations", "p_value"]
    assert sorted(summary["level"]) == ["recording", "window"]  # no duplicates
    window = summary.set_index("level").loc["window"]
    accuracy = scores[scores["level"] == "window"]["accuracy"]
    assert window["accuracy_mean"] == pytest.approx(accuracy.mean())
    assert window["accuracy_sd"] == pytest.approx(accuracy.std())
    assert window["chance"] == pytest.approx(1 / 3)


# --- rest normalisation (D6) ---

def test_rest_normalisation_removes_each_subjects_offset_and_scale(tmp_path):
    config = fake_config(tmp_path)
    config["features"]["rest_normalise"] = True
    table = fake_table()
    features = [c for c in table.columns if "__" in c]
    shifted = table.copy()
    subject = shifted[["subject"]].to_numpy()
    shifted[features] = shifted[features] * subject + 10 * subject

    plain, _ = run_experiment(table, "b", "all", "logreg", config)
    moved, _ = run_experiment(shifted, "b", "all", "logreg", config)

    score_columns = ["score_0", "score_1", "score_2"]
    np.testing.assert_allclose(moved[score_columns], plain[score_columns], atol=1e-6)
    assert (tmp_path / "b__all__logreg__rest.csv").exists()
    assert set(pd.read_csv(tmp_path / "summary.csv")["norm"]) == {"rest"}


@pytest.mark.parametrize("problem", ["control", "drift"])
def test_rest_problems_are_not_normalised_to_themselves(tmp_path, problem):
    config = fake_config(tmp_path)
    config["features"]["rest_normalise"] = True

    run_experiment(fake_table(), problem, "all", "logreg", config)

    assert (tmp_path / f"{problem}__all__logreg__none.csv").exists()


# --- the classifiers (E5) ---

MODELS = ["logreg", "lda", "svm", "rf", "knn"]


def table_with_a_clue():
    """fake_table where each class of problem (b) raises its own feature."""
    table = fake_table()
    features = [c for c in table.columns if "__" in c]
    for experiment, feature in zip((5, 6, 7), features):
        table.loc[table["experiment"] == experiment, feature] += 5.0
    return table


@pytest.mark.parametrize("model", MODELS)
def test_the_real_settings_fit_the_pipeline(model):
    config = yaml.safe_load(Path("configs/default.yaml").read_text(encoding="utf-8"))

    pipeline, grid = build(model, config)

    assert [name for name, _ in pipeline.steps] == ["scale", "select", "clf"]
    assert set(grid) <= set(pipeline.get_params())  # no misspelled setting
    assert "select__k" in grid and len(grid) > 1


@pytest.mark.parametrize("model", MODELS)
def test_every_model_learns_an_obvious_clue(model, tmp_path):
    predictions, scores = run_experiment(table_with_a_clue(), "b", "all", model,
                                         fake_config(tmp_path))

    assert scores[scores["level"] == "window"]["accuracy"].mean() > 0.8
    probabilities = predictions[["score_0", "score_1", "score_2"]].to_numpy()
    np.testing.assert_allclose(probabilities.sum(axis=1), 1.0)
    # the predicted class is the one with the highest score (the tie-break relies on it)
    assert (predictions["y_pred"] == probabilities.argmax(axis=1)).all()


@pytest.mark.parametrize("model", MODELS)
def test_every_model_gives_the_same_result_twice(model, tmp_path):
    first, _ = run_experiment(table_with_a_clue(), "b", "all", model, fake_config(tmp_path))
    second, _ = run_experiment(table_with_a_clue(), "b", "all", model, fake_config(tmp_path))

    pd.testing.assert_frame_equal(first, second)


# --- recordings that are left out (s06_ex10 is a copy of s05_ex10) ---

def test_excluded_recordings_are_never_used(tmp_path):
    config = fake_config(tmp_path)
    config["exclude_recordings"] = [[6, 10, 0]]

    predictions, _ = run_experiment(fake_table(), "a", "all", "logreg", config)

    used = set(zip(predictions["subject"], predictions["experiment"]))
    assert (6, 10) not in used
    assert (5, 10) in used and (6, 9) in used  # only that one recording is gone


def test_default_config_leaves_out_the_copied_recording():
    config = yaml.safe_load(Path("configs/default.yaml").read_text(encoding="utf-8"))

    assert config["exclude_recordings"] == [[6, 10, 0]]


# --- the E5 run script ---

def test_e5_runs_with_and_without_rest_and_skips_saved_runs(tmp_path):
    config = fake_config(tmp_path)

    first = run_all(fake_table(), config, ["b"], ["logreg"])
    again = run_all(fake_table(), config, ["b"], ["logreg", "lda"])

    assert first == ["b__all__logreg__rest", "b__all__logreg__none"]
    assert again == ["b__all__lda__rest", "b__all__lda__none"]
    assert config["features"]["rest_normalise"] is False  # the caller's config is not changed


# --- a person with a class missing is left out of that problem only ---

def test_c_runs_without_the_person_who_lost_a_class(tmp_path):
    config = fake_config(tmp_path)
    config["exclude_recordings"] = [[6, 10, 0]]

    predictions, _ = run_experiment(fake_table(), "c", "all", "logreg", config)

    assert set(predictions["subject"]) == {1, 2, 3, 4, 5}


def test_person_keeps_their_place_in_problems_they_have_every_class_for():
    table = fake_table()
    table = table[~((table["subject"] == 6) & (table["experiment"] == 10))]

    rows_a, _ = select_problem(table, "a")
    rows_c, y_c = select_problem(table, "c")

    assert set(rows_a["subject"]) == {1, 2, 3, 4, 5, 6}
    assert set(rows_c["subject"]) == {1, 2, 3, 4, 5}
    assert len(rows_c) == len(y_c)
