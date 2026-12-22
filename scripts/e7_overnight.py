"""E7 from start to finish on another computer: one command, no other files needed.

Setup, once, in a terminal inside the cloned repo:
    Mac:      python3 -m venv .venv && source .venv/bin/activate
    Windows:  py -m venv .venv ; .\\.venv\\Scripts\\Activate.ps1
    both:     python -m pip install -r requirements.txt

Run (keep the computer plugged in and awake):
    Mac:      caffeinate -i python -m scripts.e7_overnight
    Windows:  python -m scripts.e7_overnight          (first set Sleep to Never)

If it stops for any reason, run the same command again: it continues where it left off.
When it is done, send back the zip file it names, e.g. results/e7_results_knn.zip.

To share the work, give each person different models, for example:
    python -m scripts.e7_overnight --models knn
    python -m scripts.e7_overnight --models logreg

What it does: downloads the dataset (450 MB), builds the features, computes the real results
that are missing, and runs the permutation test with early stopping (scripts/run_e7.py).
A result that is no better than chance usually stops after about 100 shuffles; one that looks
better than chance needs all 500, so the total time cannot be known in advance.
"""

import argparse
import copy
import os
import platform
import zipfile
from importlib.metadata import version
from pathlib import Path

import pandas as pd

from scripts.run_e7 import FEATURES, MODELS, PROBLEMS, run_all, run_name
from src.data.download import download_dataset
from src.evaluate.experiment import run_experiment
from src.features.build import build_features, table_path
from src.features.spectral import load_config

PACKAGES = ["numpy", "scipy", "pandas", "scikit-learn", "joblib"]


def load_table(config):
    """The feature table; downloads the data and builds it the first time."""
    path = table_path(config)
    if not path.exists():
        download_dataset(config["paths"]["raw"], config["paths"]["parquet"])
        build_features(config)
    return pd.read_parquet(path)


def run_missing_results(table, config, problems, models, n_jobs):
    """The real result of every model and problem that is not in summary.csv yet."""
    settings = copy.deepcopy(config)
    settings["cv"]["n_jobs"] = n_jobs
    summary = Path(config["paths"]["results"]) / "summary.csv"
    for model in models:
        for problem in problems:
            run = run_name(problem, model, config)
            if summary.exists() and run in set(pd.read_csv(summary)["run"]):
                continue
            print(f"Real result: {run}", flush=True)
            run_experiment(table, problem, FEATURES, model, settings)


def pack(config, models):
    """Put every result file in one zip, with the computer and package versions."""
    results = Path(config["paths"]["results"])
    target = results / f"e7_results_{'_'.join(models)}.zip"
    lines = [f"{platform.platform()}, {platform.processor()}", f"python {platform.python_version()}"]
    lines += [f"{name} {version(name)}" for name in PACKAGES]
    with zipfile.ZipFile(target, "w", zipfile.ZIP_DEFLATED) as archive:
        archive.writestr("computer.txt", "\n".join(lines))
        for path in sorted(results.rglob("*.csv")):
            archive.write(path, path.relative_to(results))
    return target


def main():
    parser = argparse.ArgumentParser(description="E7 from start to finish, with early stopping.")
    parser.add_argument("--problems", nargs="+", default=PROBLEMS, choices=PROBLEMS)
    parser.add_argument("--models", nargs="+", default=MODELS, choices=MODELS)
    parser.add_argument("--jobs", type=int, default=max(1, os.cpu_count() - 2),
                        help="shuffles computed at the same time; lower it if the computer struggles")
    args = parser.parse_args()

    config = load_config()
    table = load_table(config)
    run_missing_results(table, config, args.problems, args.models, args.jobs)
    run_all(table, config, args.problems, args.models, config["permutation"]["n"], args.jobs)
    print(f"\nDONE. Please send back this file: {pack(config, args.models).resolve()}")


if __name__ == "__main__":
    main()
