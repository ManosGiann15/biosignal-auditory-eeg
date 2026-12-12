"""Ablation runner (task M4, owner: MAT).

An ablation changes one setting at a time and compares the scores with the default.
The list of ablations is in configs/ablations.yaml (docs/analysis_plan.md, Section 5).

    py -m src.ablation <feature table> --results <output folder>

Note: until the run script (D8) builds the feature table from the config, every ablation
uses the same feature table. Settings that change the features (window, EMD, rest
normalisation) only take effect once D8 exists; M5 and M6 run after it.
"""

import argparse
import copy
from pathlib import Path

import pandas as pd
import yaml

from src.evaluate.experiment import run_experiment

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


def run_ablations(table, config, plan):
    """Run every ablation x problem x model and return one comparison table."""
    rows = []
    for name, changes in plan["ablations"].items():
        settings = apply_changes(config, changes or {})
        for problem in plan["problems"]:
            for model in plan["models"]:
                print(f"Running {name}, problem {problem}, {model}")
                _, scores = run_experiment(table, problem, plan["features"],
                                           model, settings, tag=name)
                rows += summarise(scores, name, problem, model)
    return pd.DataFrame(rows)

    

def main():
    parser = argparse.ArgumentParser(description="Run all ablations, collect one table.")
    parser.add_argument("table", help="feature table (parquet)")
    parser.add_argument("--plan", default="configs/ablations.yaml")
    parser.add_argument("--config", default="configs/default.yaml")
    parser.add_argument("--results", help="output folder, instead of the config one")
    args = parser.parse_args()

    config = yaml.safe_load(Path(args.config).read_text(encoding="utf-8"))
    plan = yaml.safe_load(Path(args.plan).read_text(encoding="utf-8"))

    out_dir = Path(args.results or config["paths"]["results"]) / "ablations"
    config["paths"]["results"] = str(out_dir)

    comparison = run_ablations(pd.read_parquet(args.table), config, plan)
    comparison.to_csv(out_dir / "comparison.csv", index=False)

    print(comparison[["ablation", "problem", "model", "level", "accuracy_mean"]].round(3))
    print("Saved:", out_dir / "comparison.csv")


if __name__ == "__main__":
    main()

    