"""Classifier pipelines and the settings to tune (INTERFACES B4)."""

import warnings

from sklearn.calibration import CalibratedClassifierCV
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.ensemble import RandomForestClassifier
from sklearn.feature_selection import SelectKBest
from sklearn.linear_model import LogisticRegression
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

# shortcut: sklearn 1.10 renames C to alpha=1/C and drops C in 1.14; switch before upgrading that far
warnings.filterwarnings("ignore", message="'C' was deprecated", category=FutureWarning)


def build(model_name, config):
    """Return (pipeline, param_grid) for one classifier.

    The three steps are fitted on training subjects only:
      scale  - give every feature mean 0 and SD 1
      select - keep the k features that differ most between the classes
      clf    - the classifier
    Every entry of config["models"][model_name] is a setting to tune: `k` is for
    `select`, the others are for `clf`.
    """
    classifiers = {
        "logreg": LogisticRegression(max_iter=1000),
        "lda": LinearDiscriminantAnalysis(solver="lsqr"),  # lsqr allows shrinkage
        # SVM with RBF kernel. It gives no probabilities itself, so they are calibrated
        # on the training rows; ensemble=False keeps one SVM fitted on all of them.
        "svm": CalibratedClassifierCV(SVC(kernel="rbf"), cv=3, ensemble=False),
        "rf": RandomForestClassifier(random_state=config["seed"]),
        "knn": KNeighborsClassifier(),
    }
    settings = config["models"][model_name]

    pipeline = Pipeline([
        ("scale", StandardScaler()),
        ("select", SelectKBest()),
        ("clf", classifiers[model_name]),
    ])
    # the SVM's own settings sit one level down, inside the calibration step
    prefix = "clf__estimator__" if model_name == "svm" else "clf__"
    param_grid = {"select__k": settings["k"]}
    param_grid.update({prefix + name: values for name, values in settings.items() if name != "k"})

    return pipeline, param_grid
