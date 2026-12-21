"""M8: time-order control (docs/analysis_plan.md, Section 6).

Every subject did the tasks in the same order, so a 'condition' difference could be
time alone (fatigue, drowsiness, electrode drift). Here we check whether time alone can
be detected: rest session 1 vs rest session 3 (problem 'drift'), with the same pipeline
and the same five classifiers as (a), (b) and (c).

The permutation p-values come from E7; Holm correction across the five classifiers is
done once they are in results/summary.csv.

Run from the repo root:  py -m scripts.m8_drift
Runs already in results/summary.csv are skipped, so it can be stopped and started again.
"""

import time
from pathlib import Path

import pandas as pd
import yaml

from src.evaluate.experiment import run_experiment
from src.features.build import table_path

MODELS = ["logreg", "lda", "svm", "rf", "knn"]


def run_drift(table, config, models=MODELS, features="all"):
    """Run the drift problem for every model that is not in summary.csv yet."""
    summary = Path(config["paths"]["results"]) / "summary.csv"
    for model in models:
        # rest recordings are never rest-normalised, so the run name always ends in 'none'
        name = f"drift__{features}__{model}__none"
        if summary.exists() and name in set(pd.read_csv(summary)["run"]):
            print(f"{name}: already done, skipped")
            continue
        start = time.time()
        run_experiment(table, "drift", features, model, config)
        print(f"{name}: {(time.time() - start) / 60:.1f} min", flush=True)
    return pd.read_csv(summary).query("problem == 'drift'")


def main():
    config = yaml.safe_load(Path("configs/default.yaml").read_text(encoding="utf-8"))
    table = pd.read_parquet(table_path(config))
    results = run_drift(table, config)

    shown = ["model", "level", "accuracy_mean", "accuracy_sd", "f1_mean", "p_value"]
    print("\nDrift: rest session 1 vs 3 (chance = 0.5)")
    print(results[shown].round(3).to_string(index=False))


if __name__ == "__main__":
    main()
    