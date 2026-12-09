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
        )
    return

def run_nested_cv(X, y, groups, pipeline, param_grid, config, outer=None, inner=None):
    """Run nested cross-validation with the given pipeline and parameter grid."""

    X, y, groups = np.asarray(X), np.asarray(y), np.asarray(groups)

    if outer is None:
        outer = LeaveOneGroupOut()
    if inner is None:
        inner = GroupKFold(n_splits=config["inner_splits"])

    
    # Outer CV loop
    folds = []
    for train_idx, test_idx in outer.split(X, y, groups):

        # Check for subject overlap
        check_subject_split(groups, train_idx, test_idx)

        X_train, X_test = X[train_idx], X[test_idx]
        y_train, y_test = y[train_idx], y[test_idx]

        # Inner CV loop for hyperparameter tuning
        train_groups = groups[train_idx]
        inner_folds = list(inner.split(X_train, y_train, train_groups))
        for inner_train, inner_test in inner_folds:
            check_subject_split(train_groups, inner_train, inner_test)

        grid_search = GridSearchCV(
            estimator=pipeline,
            param_grid=param_grid,
            cv=inner_folds,
            n_jobs=config["n_jobs"],
        )
        grid_search.fit(X_train, y_train)

        # Predict the held-out subject, indexed by original row position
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