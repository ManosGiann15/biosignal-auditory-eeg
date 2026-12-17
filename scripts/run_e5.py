"""E5: every model on (a), (b) and (c), with and without rest normalisation.

Run from the repo root:  py -m scripts.run_e5        (all three problems)
                         py -m scripts.run_e5 a b    (only some)
Runs already in results/summary.csv are skipped, so it can be stopped and started again.
"""

import copy
import sys
import time
from pathlib import Path

import pandas as pd
import yaml

from src.evaluate.experiment import run_experiment
from src.features.build import table_path

MODELS = ["lda", "knn", "logreg", "rf", "svm"]  # fastest first


def run_all(table, config, problems, models, features="all"):
    """Run what is not saved yet; return the names of the runs made."""
    summary = Path(config["paths"]["results"]) / "summary.csv"
    done = []
    for model in models:
        for problem in problems:
            for rest in (True, False):
                name = f"{problem}__{features}__{model}__{'rest' if rest else 'none'}"
                if summary.exists() and name in set(pd.read_csv(summary)["run"]):
                    continue
                settings = copy.deepcopy(config)
                settings["features"]["rest_normalise"] = rest
                start = time.time()
                run_experiment(table, problem, features, model, settings)
                print(f"{name}: {(time.time() - start) / 60:.1f} min", flush=True)
                done.append(name)
    return done


if __name__ == "__main__":
    config = yaml.safe_load(Path("configs/default.yaml").read_text(encoding="utf-8"))
    problems = sys.argv[1:] or ["a", "b", "c"]
    run_all(pd.read_parquet(table_path(config)), config, problems, MODELS)
