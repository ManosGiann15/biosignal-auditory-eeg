"""Run one experiment on a feature table and save the results (INTERFACES B5).

    python -m src.evaluate.experiment <features.parquet> --problem a
"""

import argparse
from pathlib import Path

import pandas as pd
import yaml

from src.evaluate.baseline import predict_fixed
from src.evaluate.cv import run_nested_cv
from src.evaluate.metrics import per_subject_metrics
from src.models.pipeline import build
from src.preprocess.normalization import normalise_features

FEATURE_SETS = {"bandpower": ("abspower__", "relpower__"), "all": ""}
# These are tested on the rest recordings themselves, so rest cannot also be their
# reference (INTERFACES, D6; the team still has to decide their final protocol).
REST_PROBLEMS = {"control", "drift"}


def select_problem(table, problem):
    """Rows used by one problem, and their class labels (INTERFACES B1)."""
    experiment, session = table["experiment"], table["session"]
    labels = {
        "a": experiment.map({5: 0, 6: 0, 7: 0, 8: 1, 9: 1, 10: 1}),
        "b": experiment.map({5: 0, 6: 1, 7: 2}),
        "c": experiment.map({8: 0, 9: 1, 10: 2}),
        "control": experiment.map({1: 0, 2: 1}),  # eyes open vs closed
        "drift": session.map({1: 0, 3: 1}).where(experiment == 1),  # first vs third rest session
    }[problem]  # rows that the problem does not use get no label

    used = labels.notna()
    rows, labels = table[used], labels[used].astype(int)

    # a person with a class missing cannot be scored, so this problem leaves them out
    complete = labels.groupby(rows["subject"]).transform("nunique") == labels.nunique()
    return rows[complete], labels[complete]


def drop_excluded(table, config):
    """Table without the recordings listed in config["exclude_recordings"]."""
    excluded = {tuple(r) for r in config.get("exclude_recordings", [])}
    recordings = zip(table["subject"], table["experiment"], table["session"])
    return table[[r not in excluded for r in recordings]]


def run_experiment(
    table,
    problem,
    features,
    model_name,
    config,
    tag="",
    *,
    fixed_params=None,
):
    """Evaluate one classifier and save predictions, scores and summary.

    With fixed_params=None, preserve the existing nested
    cross-validation and hyperparameter optimisation procedure.

    With fixed_params supplied, evaluate predefined classifier
    settings using leave-one-subject-out cross-validation.
    """
    table = drop_excluded(table, config)
    columns = [c for c in table.columns
               if "__" in c and c.startswith(FEATURE_SETS[features])]

    norm = "none"
    if config["features"]["rest_normalise"] and problem not in REST_PROBLEMS:
        norm = "rest"
        # must happen before select_problem, which drops the rest recordings
        table = normalise_features(table, columns, config)
    rows, y = select_problem(table, problem)

    pipeline, param_grid = build(model_name, config)

    if fixed_params is None:
        # Existing E5 evaluation and optimisation procedure.
        out = run_nested_cv(
            rows[columns],
            y,
            rows["subject"],
            pipeline,
            param_grid,
            config["cv"],
        )

    else:
        # D8 fixed-parameter baseline evaluation.
        if not isinstance(fixed_params, dict) or not fixed_params:
            raise ValueError(
                "Fixed baseline parameters must be a non-empty dictionary."
            )

        if not tag:
            tag = "baseline"

        pipeline.set_params(**fixed_params)

        out = predict_fixed(
            rows[columns],
            y,
            rows["subject"],
            pipeline,
        )

    # out has the same row order as rows, so the ids can be joined by position
    ids = rows[["subject", "experiment", "session", "window"]].reset_index(drop=True)
    predictions = ids.join(out.drop(columns="subject"))
    scores = per_subject_metrics(predictions)

    run = f"{problem}__{features}__{model_name}__{norm}" + (f"__{tag}" if tag else "")

    # one row per level: mean and SD across the left-out subjects
    by_level = scores.drop(columns="subject").groupby("level")
    mean, sd = by_level.mean().add_suffix("_mean"), by_level.std().add_suffix("_sd")
    summary = pd.DataFrame([
        {"run": run, "problem": problem, "features": features, "model": model_name,
         "norm": norm, "tag": tag, "level": level, "chance": 1 / y.nunique(),
         "n_permutations": None, "p_value": None,  # filled by E6
         **mean.loc[level], **sd.loc[level]}
        for level in mean.index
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
