"""Run one experiment on a feature table and save the results (INTERFACES B5).

    python -m src.evaluate.experiment <features.parquet> --problem a
"""

import argparse
from pathlib import Path

import pandas as pd
import yaml

from src.evaluate.cv import run_nested_cv
from src.evaluate.metrics import per_subject_metrics
from src.models.pipeline import build

FEATURE_SETS = {"bandpower": ("abspower__", "relpower__"), "all": ""}


def select_problem(table, problem) -> tuple[pd.DataFrame, pd.Series]:
    """Rows used by one problem, and their class labels (INTERFACES B1)."""
    experiment, session = table["experiment"], table["session"]
    labels = {
        "a": experiment.map({5: 0, 6: 0, 7: 0, 8: 1, 9: 1, 10: 1}),
        "b": experiment.map({5: 0, 6: 1, 7: 2}),
        "c": experiment.map({8: 0, 9: 1, 10: 2}),
        "control": experiment.map({1: 0, 2: 1}), # open or closed eyes
        "drift": session.map({1: 0, 3: 1}).where(experiment == 1), # when the task is the same, does the signal drift over time? 
    }[problem]  # rows that the problem does not use get no label

    used = labels.notna()
    return table[used], labels[used].astype(int)


def run_experiment(table, problem, features, model_name, config, tag="") -> tuple[pd.DataFrame, pd.DataFrame]:
    """Cross-validate one model on one problem; write predictions, scores, summary."""
    rows, y = select_problem(table, problem)
    columns = [c for c in table.columns
               if "__" in c and c.startswith(FEATURE_SETS[features])]

    pipeline, param_grid = build(model_name, config)
    out = run_nested_cv(rows[columns], y, rows["subject"],
                        pipeline, param_grid, config["cv"])

    # run_nested_cv keeps the input row order, so the ids line up by position
    ids = rows[["experiment", "session", "window"]].reset_index(drop=True)
    predictions = pd.concat([out["subject"], ids, out.drop(columns="subject")], axis=1)
    scores = per_subject_metrics(predictions)

    norm = "none"  # shortcut: no rest normalisation, add it when D6 exists
    run = f"{problem}__{features}__{model_name}__{norm}" + (f"__{tag}" if tag else "")

    # mean and SD across the left-out subjects
    stats = scores.drop(columns="subject").groupby("level").agg(["mean", "std"])
    stats.columns = [f"{m}_{'sd' if s == 'std' else s}" for m, s in stats.columns]
    info = {"run": run, "problem": problem, "features": features,
            "model": model_name, "norm": norm, "tag": tag}
    summary = pd.DataFrame([
        {**info, "level": level, "chance": 1 / y.nunique(),
         "n_permutations": None, "p_value": None, **stats.loc[level]}  # filled by E6
        for level in stats.index
    ])

    results = Path(config["paths"]["results"])
    (results / "predictions").mkdir(parents=True, exist_ok=True)
    predictions.to_csv(results / "predictions" / f"{run}.csv", index=False)
    scores.to_csv(results / f"{run}.csv", index=False)

    summary_path = results / "summary.csv"
    if summary_path.exists():  # keep the other runs, replace this one
        old = pd.read_csv(summary_path)
        summary = pd.concat([old[old["run"] != run], summary])
    summary.to_csv(summary_path, index=False)

    return predictions, scores


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Run one experiment.")
    parser.add_argument("table", help="feature table (parquet)")
    parser.add_argument("--problem", default="a")
    parser.add_argument("--features", default="all", choices=FEATURE_SETS)
    parser.add_argument("--model", default="logreg")
    parser.add_argument("--config", default="configs/default.yaml")
    parser.add_argument("--results", help="output folder, instead of the config one")
    args = parser.parse_args()

    config = yaml.safe_load(Path(args.config).read_text(encoding="utf-8"))
    if args.results:
        config["paths"]["results"] = args.results

    _, scores = run_experiment(pd.read_parquet(args.table), args.problem,
                               args.features, args.model, config)
    print(scores.drop(columns="subject").groupby("level").mean().round(3))
