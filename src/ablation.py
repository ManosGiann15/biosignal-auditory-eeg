"""Ablation runner (task M4, owner: MAT).

An ablation changes one setting at a time and compares the scores with the default.
The list of ablations is in configs/ablations.yaml (docs/analysis_plan.md, Section 5).

    py -m src.ablation
    py -m src.ablation --resume    (continue after stopping: finished runs are kept)

Window and EMD ablations change the features themselves, so every ablation gets the
feature table built with its own settings (F7, src/features/build.py). A table that was
built before is loaded from data/processed/ instead of being built again.
"""

import argparse
import copy
from pathlib import Path

import pandas as pd
import yaml

from src.evaluate.experiment import REST_PROBLEMS, run_experiment
from src.features.build import build_features, table_path

METRICS = ["accuracy", "sensitivity", "specificity", "f1"]


def apply_changes(config, changes):
    """Return a copy of `config` with `changes` written over it.

    Example: changes = {"window": {"length_s": 2.0}} changes only the window length.
    A misspelled setting raises KeyError instead of being silently ignored.
    """
    new = copy.deepcopy(config)
    for key, value in changes.items():
        if key not in new:
            raise KeyError(f"Unknown setting: {key}")
        if isinstance(value, dict):
            new[key] = apply_changes(new[key], value)
        else:
            new[key] = value
    return new


def summarise(scores, ablation, problem, model):
    """One row per level (window, recording): mean and SD across subjects."""
    rows = []
    for level, group in scores.groupby("level", sort=False):
        row = {"ablation": ablation, "problem": problem, "model": model,
               "level": level, "n_subjects": len(group)}
        for metric in METRICS:
            row[f"{metric}_mean"] = group[metric].mean()
            row[f"{metric}_sd"] = group[metric].std()
        rows.append(row)
    return rows


def load_or_build(settings):
    """Feature table for these settings: load it if it exists, otherwise build it (F7)."""
    path = table_path(settings)
    if path.exists():
        print(f"Loading {path.name}")
        return pd.read_parquet(path)
    print(f"Building {path.name} (this takes several minutes)")
    return build_features(settings)


def score_path(settings, problem, features, model, ablation):
    """Per-subject score file that run_experiment writes for this run."""
    norm = ("rest" if settings["features"]["rest_normalise"]
            and problem not in REST_PROBLEMS else "none")
    run = f"{problem}__{features}__{model}__{norm}__{ablation}"
    return Path(settings["paths"]["results"]) / f"{run}.csv"


def run_ablations(config, plan, load_table=load_or_build, resume=False):
    """Run every ablation x problem x model and return one comparison table.

    load_table(settings) returns the feature table for those settings, so that every
    window and EMD ablation is run on its own features.

    resume=True keeps the runs whose score file already exists in the results folder
    and only runs the missing ones, so a stopped run can be continued. Use it only if
    nothing in the code, data or settings changed since those files were written.
    """
    rows = []
    for name, changes in plan["ablations"].items():
        settings = apply_changes(config, changes or {})
        table = None  # loaded only if this ablation still has runs to do
        for problem in plan["problems"]:
            for model in plan["models"]:
                done = score_path(settings, problem, plan["features"], model, name)
                if resume and done.exists():
                    print(f"Already done, skipping {name}, problem {problem}, {model}")
                    scores = pd.read_csv(done)
                else:
                    if table is None:
                        table = load_table(settings)
                    print(f"Running {name}, problem {problem}, {model}")
                    _, scores = run_experiment(table, problem, plan["features"],
                                               model, settings, tag=name)
                rows += summarise(scores, name, problem, model)
    return pd.DataFrame(rows)


def main():
    parser = argparse.ArgumentParser(description="Run all ablations, collect one table.")
    parser.add_argument("--table", help="TESTING ONLY: use this one feature table for every ablation")
    parser.add_argument("--plan", default="configs/ablations.yaml")
    parser.add_argument("--config", default="configs/default.yaml")
    parser.add_argument("--results", help="output folder, instead of the config one")
    parser.add_argument("--resume", action="store_true",
                        help="continue a stopped run: skip runs whose results already exist")
    args = parser.parse_args()

    config = yaml.safe_load(Path(args.config).read_text(encoding="utf-8"))
    plan = yaml.safe_load(Path(args.plan).read_text(encoding="utf-8"))

    out_dir = Path(args.results or config["paths"]["results"]) / "ablations"
    config["paths"]["results"] = str(out_dir)

    if args.table:
        print("WARNING: one feature table for every ablation, so window and EMD "
              "ablations are not real. Use this for testing only.")
        fixed_table = pd.read_parquet(args.table)

        def load_table(settings):
            return fixed_table
    else:
        load_table = load_or_build

    comparison = run_ablations(config, plan, load_table, resume=args.resume)
    comparison.to_csv(out_dir / "comparison.csv", index=False)

    print(comparison[["ablation", "problem", "model", "level", "accuracy_mean"]].round(3))
    print("Saved:", out_dir / "comparison.csv")


if __name__ == "__main__":
    main()