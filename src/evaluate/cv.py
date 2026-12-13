"""Subject-wise nested cross-validation (task E1)."""

import numpy as np
import pandas as pd
from sklearn.model_selection import GridSearchCV, GroupKFold, LeaveOneGroupOut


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
