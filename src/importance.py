"""Feature importance on the held-out subject (task M7, owner: MAT).

Which features does a classifier actually rely on? For every left-out subject:
  1. train the model on the other subjects, exactly as in the main results (nested CV);
  2. measure its accuracy on the left-out subject;
  3. shuffle one feature at a time on that subject only and measure the accuracy again.
The drop in accuracy is that feature's importance for that subject. A feature the model
does not use (or that SelectKBest dropped) gets an importance of 0.

Two cautions (docs/analysis_plan.md): correlated features share their importance, so a
feature can look unimportant because a similar one carries the same information; and
importance means little when the accuracy itself is at chance.
"""

import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score
from sklearn.model_selection import GridSearchCV, GroupKFold, LeaveOneGroupOut

from src.evaluate.cv import check_subject_split
from src.evaluate.experiment import (FEATURE_SETS, REST_PROBLEMS, drop_excluded,
                                     select_problem)
from src.preprocess.normalization import normalise_features


def problem_data(table, problem, features, config):
    """Rows, labels and feature columns of one problem, prepared as in run_experiment."""
    table = drop_excluded(table, config)
    columns = [c for c in table.columns
               if "__" in c and c.startswith(FEATURE_SETS[features])]
    if config["features"]["rest_normalise"] and problem not in REST_PROBLEMS:
        table = normalise_features(table, columns, config)  # before the rest rows go
    rows, y = select_problem(table, problem)
    return rows, y, columns


def held_out_importance(X, y, groups, pipeline, param_grid, cv_config, n_repeats=10, seed=42):
    """Permutation importance on each left-out subject.

    Returns one row per subject and feature: subject, feature (column position),
    baseline accuracy and importance (mean accuracy drop over n_repeats shuffles).
    """
    X, y, groups = np.asarray(X, dtype=float), np.asarray(y), np.asarray(groups)
    rng = np.random.default_rng(seed)
    inner = GroupKFold(n_splits=cv_config["inner_splits"])
    rows = []
    for train, test in LeaveOneGroupOut().split(X, y, groups):
        check_subject_split(groups, train, test)
        inner_folds = list(inner.split(X[train], y[train], groups[train]))
        search = GridSearchCV(pipeline, param_grid, cv=inner_folds, n_jobs=cv_config["n_jobs"])
        search.fit(X[train], y[train])

        X_test, y_test = X[test], y[test]
        baseline = accuracy_score(y_test, search.predict(X_test))
        for j in range(X.shape[1]):
            drops = []
            for _ in range(n_repeats):
                shuffled = X_test.copy()
                shuffled[:, j] = rng.permutation(shuffled[:, j])
                drops.append(baseline - accuracy_score(y_test, search.predict(shuffled)))
            rows.append({"subject": groups[test][0], "feature": j,
                         "baseline": baseline, "importance": float(np.mean(drops))})
    return pd.DataFrame(rows)


def rank_features(importance, names, top_n=10):
    """One row per feature, most important first, with the spread across subjects.

    median and q25/q75 are across left-out subjects; top_share is the share of subjects
    for whom the feature is among their top_n.
    """
    table = importance.assign(feature=[names[j] for j in importance["feature"]])
    table["rank"] = table.groupby("subject")["importance"].rank(ascending=False, method="first")
    ranked = table.groupby("feature").agg(
        mean=("importance", "mean"),
        median=("importance", "median"),
        q25=("importance", lambda v: v.quantile(0.25)),
        q75=("importance", lambda v: v.quantile(0.75)),
        top_share=("rank", lambda r: (r <= top_n).mean()),
    )
    return ranked.sort_values(["median", "mean"], ascending=False)