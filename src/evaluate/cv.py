import numpy as np
import pandas as pd
from sklearn.model_selection import GridSearchCV, GroupKFold, LeaveOneGroupOut

def check_subject_split(groups, train_idx, test_idx):
    """Check that the train and test indices do not overlap in terms of subjects."""

    groups = np.asarray(groups)  # indices are row positions, not pandas labels
    train_subjects = set(groups[train_idx])
    test_subjects = set(groups[test_idx])

    overlap = train_subjects.intersection(test_subjects)

    if overlap:
        raise ValueError(
            f"Train and test indices overlap in terms of subjects: {overlap}"
        ) # silent if passed
    return

def run_nested_cv(X, y, groups, pipeline, param_grid, config, outer=None, inner=None):
    """Train and test the model so that it is always tested on unseen people.

    Two loops ("nested" cross-validation):
      Outer loop: hide one subject, train on the other 19, predict the hidden
                  one. Repeat until every subject has been hidden once.
      Inner loop: using those 19 subjects only, try every setting in param_grid
                  and keep the best. The hidden subject has no say in this.

    Raises ValueError if any split puts a subject in both train and test.
    """

    X, y, groups = np.asarray(X), np.asarray(y), np.asarray(groups)

    if outer is None:
        outer = LeaveOneGroupOut()  # each turn hides exactly one subject
    if inner is None:
        # Divides the remaining subjects into groups
        inner = GroupKFold(n_splits=config["inner_splits"])

    # Outer loop: one turn per hidden subject. train_idx and test_idx are row numbers.
    folds = []
    for train_idx, test_idx in outer.split(X, y, groups):

        # Stop if you spot data leakage.
        check_subject_split(groups, train_idx, test_idx)

        X_train, X_test = X[train_idx], X[test_idx]
        y_train, y_test = y[train_idx], y[test_idx]

        # Inner splits are built from the training rows only, and checked too.
        # Their row numbers count within X_train, not within X.
        train_groups = groups[train_idx]
        inner_folds = list(inner.split(X_train, y_train, train_groups))
        for inner_train, inner_test in inner_folds:
            check_subject_split(train_groups, inner_train, inner_test)

        # Inner loop: score every setting on the inner splits, then retrain the
        # best one on all training rows. Scaling and feature selection are steps
        # of the pipeline, so they never see the hidden subject either.
        grid_search = GridSearchCV(
            estimator=pipeline,
            param_grid=param_grid,
            cv=inner_folds,
            n_jobs=config["n_jobs"],
        )
        grid_search.fit(X_train, y_train)

        # Predict the hidden subject. The index keeps the original row numbers.
        fold = pd.DataFrame(
            grid_search.predict_proba(X_test),
            columns=[f"score_{c}" for c in grid_search.classes_],
            index=test_idx,
        )

        fold.insert(0, "y_pred", grid_search.predict(X_test))
        fold.insert(0, "y_true", y_test)
        fold.insert(0, "subject", groups[test_idx])
        folds.append(fold)

    return pd.concat(folds).sort_index()
