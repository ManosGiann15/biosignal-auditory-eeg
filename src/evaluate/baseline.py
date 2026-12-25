"""D8: Fixed-parameter subject-wise baseline evaluation.

The standard pipeline evaluates predefined classifier settings
using leave-one-subject-out cross-validation.

Hyperparameter optimisation remains available through the
existing nested cross-validation implementation.
"""

import numpy as np
import pandas as pd

from sklearn.base import clone
from sklearn.model_selection import LeaveOneGroupOut

from src.evaluate.cv import check_subject_split


def predict_fixed(X, y, groups, pipeline):
    """Evaluate a fixed classifier pipeline on unseen subjects.

    Each outer fold fits a fresh clone of the complete pipeline.
    Scaling, feature selection and classifier fitting therefore
    use only the training participants.

    Returns predictions and class probabilities in the original
    input row order, following the existing evaluation interface.
    """

    X = np.asarray(X)
    y = np.asarray(y)
    groups = np.asarray(groups)

    if X.ndim != 2:
        raise ValueError("X must be a two-dimensional array.")

    if y.ndim != 1 or groups.ndim != 1:
        raise ValueError("Labels and groups must be one-dimensional.")

    if not (len(X) == len(y) == len(groups)):
        raise ValueError("X, y and groups must have equal lengths.")

    if len(np.unique(groups)) < 2:
        raise ValueError("At least two subjects are required.")

    classes = np.unique(y)

    if len(classes) < 2:
        raise ValueError("At least two classes are required.")

    outer = LeaveOneGroupOut()
    folds = []

    for train, test in outer.split(X, y, groups):

        check_subject_split(groups, train, test)

        if not np.array_equal(np.unique(y[train]), classes):
            raise ValueError(
                "Training fold does not contain every class."
            )

        fitted = clone(pipeline)
        fitted.fit(X[train], y[train])

        predictions = fitted.predict(X[test])
        probabilities = fitted.predict_proba(X[test])

        if not np.isfinite(probabilities).all():
            raise ValueError("Non-finite prediction probabilities.")

        if not np.allclose(
            probabilities.sum(axis=1),
            1.0,
            atol=1e-8,
            rtol=0,
        ):
            raise ValueError("Invalid probability sums.")

        fold = pd.DataFrame(
            {
                "subject": groups[test],
                "y_true": y[test],
                "y_pred": predictions,
            },
            index=test,
        )

        for column, label in enumerate(fitted.classes_):
            fold[f"score_{label}"] = probabilities[:, column]

        folds.append(fold)

    output = pd.concat(folds).sort_index()

    if not np.array_equal(output.index, np.arange(len(y))):
        raise RuntimeError(
            "Each input row must receive exactly one prediction."
        )

    return output
