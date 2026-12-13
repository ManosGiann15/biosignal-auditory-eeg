"""Subject-wise nested cross-validation (task E1) and permutation test (task E6)."""

import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from sklearn.model_selection import GridSearchCV, GroupKFold, LeaveOneGroupOut

from src.evaluate.metrics import per_subject_metrics

RECORDING = ["subject", "experiment", "session"]  # together they name one recording


def check_subject_split(groups, train_idx, test_idx):
    """Raise ValueError if a subject is in both train and test."""
    groups = np.asarray(groups)  # indices are row positions, not pandas labels
    overlap = set(groups[train_idx]) & set(groups[test_idx])
    if overlap:
        raise ValueError(f"Train and test indices overlap in terms of subjects: {overlap}")


def run_nested_cv(X, y, groups, pipeline, param_grid, config, outer=None, inner=None):
    """Predict every subject with a model that never saw that subject.

    Outer loop: hide one subject, train on the others, predict the hidden one.
    Inner loop (GridSearchCV): choose the settings using the training subjects only.

    `outer` and `inner` are only changed by the tests, to check that a bad split is caught.
    Returns one row per input row, in input order: subject, y_true, y_pred, score_<class>.
    """
    X, y, groups = np.asarray(X), np.asarray(y), np.asarray(groups)
    outer = outer or LeaveOneGroupOut()
    inner = inner or GroupKFold(n_splits=config["inner_splits"])

    folds = []
    for train, test in outer.split(X, y, groups):
        check_subject_split(groups, train, test)

        # row numbers of the inner splits count within the training rows
        inner_folds = list(inner.split(X[train], y[train], groups[train]))
        for inner_train, inner_test in inner_folds:
            check_subject_split(groups[train], inner_train, inner_test)

        # scaling and feature selection are pipeline steps, so they are fitted on training rows only
        search = GridSearchCV(pipeline, param_grid, cv=inner_folds, n_jobs=config["n_jobs"])
        search.fit(X[train], y[train])

        fold = pd.DataFrame({"subject": groups[test], "y_true": y[test],
                             "y_pred": search.predict(X[test])}, index=test)
        scores = search.predict_proba(X[test])
        for column, label in enumerate(search.classes_):
            fold[f"score_{label}"] = scores[:, column]
        folds.append(fold)

    return pd.concat(folds).sort_index()


def shuffle_labels(y, recordings, rng):
    """Shuffle the labels of whole recordings within each subject.

    `recordings` has one row per window, in the order of `y`, with the RECORDING columns.
    All windows of a recording get the same new label, and each subject keeps the same
    set of labels. Returns a new array; `y` is not changed.
    """
    windows = recordings[RECORDING].assign(y=np.asarray(y))
    per_recording = windows.drop_duplicates(RECORDING).copy()
    per_recording["y"] = per_recording.groupby("subject")["y"].transform(rng.permutation)
    # a left merge keeps the window order
    return windows[RECORDING].merge(per_recording, on=RECORDING, how="left")["y"].to_numpy()


def _mean_accuracy(X, y, ids, pipeline, param_grid, config):
    """One full nested CV; accuracy averaged over the left-out subjects, per level."""
    out = run_nested_cv(X, y, ids["subject"], pipeline, param_grid, config)
    scores = per_subject_metrics(ids.join(out.drop(columns="subject")))
    return scores.groupby("level")["accuracy"].mean()


def permutation_test(X, y, recordings, pipeline, param_grid, config,
                     n_permutations, seed=42, n_jobs=1):
    """Could this accuracy be luck? Rerun the whole nested CV on shuffled labels.

    p = (1 + shuffles scoring at least as high as the real labels) / (1 + n_permutations)

    `config` is the `cv` part of the settings. `n_jobs` runs shuffles in parallel; set
    config["n_jobs"] to 1 when you use it.
    Returns (result, null): `result` has one row per level (window, recording) with
    accuracy, p_value and n_permutations; `null` has the accuracy of every shuffle.
    """
    ids = recordings[RECORDING].reset_index(drop=True)
    real = _mean_accuracy(X, y, ids, pipeline, param_grid, config)

    # all shuffles are drawn here, so the result does not depend on n_jobs
    rng = np.random.default_rng(seed)
    shuffles = [shuffle_labels(y, ids, rng) for _ in range(n_permutations)]
    null = pd.DataFrame(Parallel(n_jobs=n_jobs)(
        delayed(_mean_accuracy)(X, fake, ids, pipeline, param_grid, config)
        for fake in shuffles
    )).reset_index(drop=True)

    # the small margin makes a tie count even if rounding differs in the last digit
    at_least_as_high = (null >= real - 1e-12).sum()
    result = pd.DataFrame({"accuracy": real,
                           "p_value": (1 + at_least_as_high) / (1 + n_permutations),
                           "n_permutations": n_permutations})
    return result, null
