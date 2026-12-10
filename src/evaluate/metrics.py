"""Scores per left-out subject (INTERFACES B6) and recording-level majority vote."""

import numpy as np
import pandas as pd
from sklearn.metrics import confusion_matrix


def compute_metrics(y_true, y_pred, n_classes):
    """Accuracy, sensitivity, specificity and F1 for labels 0 .. n_classes - 1.

    Accuracy is the share predicted correctly. For two classes the other three
    describe class 1. For three they are each class against the other two,
    averaged over the three.
    """
    counts = confusion_matrix(y_true, y_pred, labels=range(n_classes))
    if (counts.sum(axis=1) == 0).any():
        raise ValueError("Every class needs at least one true sample.")

    tp = np.diag(counts)
    fn = counts.sum(axis=1) - tp
    fp = counts.sum(axis=0) - tp
    tn = counts.sum() - tp - fn - fp

    reported = [1] if n_classes == 2 else list(range(n_classes))

    return {
        "accuracy": float(tp.sum() / counts.sum()),
        "sensitivity": float((tp / (tp + fn))[reported].mean()),
        "specificity": float((tn / (tn + fp))[reported].mean()),
        "f1": float((2 * tp / (2 * tp + fp + fn))[reported].mean()),
    }


def score_columns(predictions):
    return sorted(c for c in predictions.columns if c.startswith("score_"))


def majority_vote(predictions):
    """One prediction per recording: the class predicted for most of its windows.

    A tie goes to the tied class with the highest mean score over the
    recording's windows (INTERFACES, decision 8).
    """
    columns = score_columns(predictions)
    keys = ["subject", "experiment", "session"]

    rows = []
    for ids, windows in predictions.groupby(keys):
        votes = np.bincount(windows["y_pred"], minlength=len(columns))
        confidence = windows[columns].mean().to_numpy()
        winner = np.where(votes == votes.max(), confidence, -np.inf).argmax()
        rows.append([*ids, windows["y_true"].iloc[0], winner])

    return pd.DataFrame(rows, columns=keys + ["y_true", "y_pred"])


def per_subject_metrics(predictions):
    """Table [level, subject, accuracy, sensitivity, specificity, f1] (INTERFACES B5)."""
    n_classes = len(score_columns(predictions))
    levels = {"window": predictions, "recording": majority_vote(predictions)}

    rows = []
    for level, table in levels.items():
        for subject, part in table.groupby("subject"):
            scores = compute_metrics(part["y_true"], part["y_pred"], n_classes)
            rows.append({"level": level, "subject": subject, **scores})

    return pd.DataFrame(rows)
