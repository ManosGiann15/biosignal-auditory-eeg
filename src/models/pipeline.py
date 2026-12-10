"""Classifier pipelines and the settings to tune (INTERFACES B4)."""

import warnings

from sklearn.feature_selection import SelectKBest
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

# shortcut: sklearn 1.10 renames C to alpha=1/C and drops C in 1.14; switch before upgrading that far
warnings.filterwarnings("ignore", message="'C' was deprecated", category=FutureWarning)


def build(model_name, config):
    """Return (pipeline, param_grid) for one classifier.

    The three steps are fitted on training subjects only:
      scale  - give every feature mean 0 and SD 1
      select - keep the k features that differ most between the classes
      clf    - the classifier
    """
    classifiers = {"logreg": LogisticRegression(max_iter=1000)}
    settings = config["models"][model_name]

    pipeline = Pipeline([
        ("scale", StandardScaler()),
        ("select", SelectKBest()),
        ("clf", classifiers[model_name]),
    ])
    param_grid = {"select__k": settings["k"], "clf__C": settings["C"]}

    return pipeline, param_grid
