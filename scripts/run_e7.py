"""E7: permutation test on the 20 main results (docs/analysis_plan.md, Sections 3 and 6).

Is each result better than guessing? The labels of whole recordings are shuffled within
each subject and the whole nested CV is repeated, 500 times per result.

Run from the repo root:
    py -m scripts.run_e7                                (all 20 results, fastest models first)
    py -m scripts.run_e7 --models lda knn --problems a b --jobs 10

It can be stopped with Ctrl+C and started again with the same command: every finished
shuffle is saved in results/permutations/<run>.csv and is not computed twice.

p-values are written only for results that have all their shuffles (permutation.n in the
config), to results/summary.csv and results/e7_pvalues.csv. A smaller --shuffles only
saves scores and shows how long a shuffle takes.
"""

import argparse
import hashlib
import os
import time
from pathlib import Path

import numpy as np
import pandas as pd
import yaml
from joblib import Parallel, delayed, parallel_config
from threadpoolctl import threadpool_limits

from src.evaluate.cv import RECORDING, _mean_accuracy, shuffle_labels
from src.evaluate.experiment import FEATURE_SETS, REST_PROBLEMS, drop_excluded, select_problem
from src.features.build import table_path
from src.models.pipeline import build
from src.preprocess.normalization import normalise_features
from src.stats.paired import holm

MODELS = ["lda", "knn", "logreg", "rf", "svm"]  # fastest first
PROBLEMS = ["a", "b", "c", "drift"]
FEATURES = "all"
LEVELS = ["window", "recording"]
HOLM_GROUPS = [["a", "b", "c"], ["drift"]]  # corrected separately (plan, Sections 3 and 6)
TIE_MARGIN = 1e-12  # as in permutation_test: a tie counts even if rounding differs


def run_name(problem, model, config):
    rest = config["features"]["rest_normalise"] and problem not in REST_PROBLEMS
    return f"{problem}__{FEATURES}__{model}__{'rest' if rest else 'none'}"


def prepare(table, problem, config):
    """Features, labels and recording ids, in the same order of steps as run_experiment."""
    table = drop_excluded(table, config)
    columns = [c for c in table.columns
               if "__" in c and c.startswith(FEATURE_SETS[FEATURES])]
    if config["features"]["rest_normalise"] and problem not in REST_PROBLEMS:
        table = normalise_features(table, columns, config)
    rows, y = select_problem(table, problem)
    return rows[columns].to_numpy(), y.to_numpy(), rows[RECORDING].reset_index(drop=True)


def fingerprint(X, y, ids, pipeline, grid, config):
    """Short code of everything the scores depend on, so old and new shuffles never mix."""
    code = hashlib.sha256()
    for part in (X, y, ids.to_numpy()):
        code.update(np.ascontiguousarray(part).tobytes())
    code.update(repr((pipeline, grid, config["cv"]["inner_splits"], config["seed"])).encode())
    return code.hexdigest()[:12]


# ----------------------------------------------------------------------
# Shuffles
# ----------------------------------------------------------------------

def score_labels(X, y, ids, pipeline, grid, cv_config):
    """Accuracy of one full nested CV at both levels, and how long it took."""
    start = time.perf_counter()
    accuracy = _mean_accuracy(X, y, ids, pipeline, grid, cv_config)
    return {**{level: accuracy[level] for level in LEVELS},
            "seconds": time.perf_counter() - start}


def permutation_path(config, run):
    return Path(config["paths"]["results"]) / "permutations" / f"{run}.csv"


def load_scores(path):
    """Saved scores: shuffle 0 is the real labels, the others are 1, 2, 3, ..."""
    if not path.exists():
        return []
    return pd.read_csv(path).to_dict("records")


def save_scores(rows, path):
    """Write to a second file and swap, so that stopping midway cannot damage the scores."""
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(".tmp")
    pd.DataFrame(rows).to_csv(temporary, index=False)
    os.replace(temporary, path)


def check_real_score(run, real, config):
    """Stop if the real labels do not give the accuracy that is in summary.csv."""
    summary = pd.read_csv(Path(config["paths"]["results"]) / "summary.csv")
    saved = summary[summary["run"] == run].set_index("level")["accuracy_mean"]
    for level in LEVELS:
        if abs(real[level] - saved[level]) > 1e-9:
            raise SystemExit(f"STOPPED. {run}, {level} level: accuracy is {real[level]:.6f} "
                             f"now, but {saved[level]:.6f} in summary.csv.")


def run_shuffles(table, problem, model, config, n_shuffles, n_jobs):
    """Compute and save the shuffles of one result that are not saved yet."""
    run = run_name(problem, model, config)
    path = permutation_path(config, run)
    X, y, ids = prepare(table, problem, config)
    pipeline, grid = build(model, config)
    code = fingerprint(X, y, ids, pipeline, grid, config)

    rows = load_scores(path)
    if any(row["fingerprint"] != code for row in rows):
        raise SystemExit(f"STOPPED. {path} was made with other data or settings. "
                         "Move it away to start this result again.")

    if not rows:  # the real labels first; here the grid search uses the cores
        with threadpool_limits(1):
            real = score_labels(X, y, ids, pipeline, grid, {**config["cv"], "n_jobs": n_jobs})
        check_real_score(run, real, config)
        rows = [{"shuffle": 0, **real, "fingerprint": code}]
        save_scores(rows, path)
    check_real_score(run, rows[0], config)

    # Every shuffle is drawn here, always in the same order as in permutation_test, so it
    # does not matter how many jobs there are or how often the script was restarted.
    rng = np.random.default_rng(config["seed"])
    shuffles = [shuffle_labels(y, ids, rng) for _ in range(n_shuffles)]
    todo = shuffles[len(rows) - 1:]
    print(f"{run}: real score matches summary.csv, {len(rows) - 1} shuffles saved, "
          f"{len(todo)} to do", flush=True)

    # One shuffle per core: no parallel grid search and one BLAS thread inside each.
    one_core = {**config["cv"], "n_jobs": 1}
    with parallel_config(backend="loky", inner_max_num_threads=1):
        scores = Parallel(n_jobs=n_jobs, return_as="generator")(
            delayed(score_labels)(X, fake, ids, pipeline, grid, one_core) for fake in todo)
        for score in scores:  # they arrive in shuffle order
            rows.append({"shuffle": len(rows), **score, "fingerprint": code})
            save_scores(rows, path)
            done = len(rows) - 1
            if done % 10 == 0 or done == n_shuffles:
                minutes = np.mean([row["seconds"] for row in rows[1:]]) / 60
                left = minutes * (n_shuffles - done) / n_jobs / 60
                print(f"  {done}/{n_shuffles}, {minutes:.1f} min per shuffle, "
                      f"about {left:.1f} h left", flush=True)


# ----------------------------------------------------------------------
# p-values
# ----------------------------------------------------------------------

def p_value(scores, level):
    """(1 + shuffles scoring at least as high as the real labels) / (1 + shuffles)."""
    real, null = scores[level].iloc[0], scores[level].iloc[1:]
    return (1 + (null >= real - TIE_MARGIN).sum()) / (1 + len(null))


def collect(config, chance):
    """One row per finished result and level; Holm only for groups that are complete."""
    n = config["permutation"]["n"]
    rows = []
    for problem in PROBLEMS:
        for model in MODELS:
            run = run_name(problem, model, config)
            scores = pd.DataFrame(load_scores(permutation_path(config, run)))
            if len(scores) < 1 + n:
                continue
            scores = scores.iloc[:1 + n]
            rows += [{"run": run, "problem": problem, "model": model, "level": level,
                      "accuracy": scores[level].iloc[0], "chance": chance[run],
                      "p_value": p_value(scores, level), "p_holm": np.nan,
                      "correction": "uncorrected", "n_permutations": n,
                      "runtime_core_hours": scores["seconds"].iloc[1:].sum() / 3600}
                     for level in LEVELS]

    table = pd.DataFrame(rows)
    if table.empty:
        return table
    for group in HOLM_GROUPS:
        members = table["problem"].isin(group) & (table["level"] == "window")
        size = len(group) * len(MODELS)
        if members.sum() == size:
            table.loc[members, "p_holm"] = holm(table.loc[members, "p_value"])
            table.loc[members, "correction"] = f"Holm, {size} results"
        else:
            table.loc[members, "correction"] = f"Holm pending, {members.sum()} of {size} done"
    return table


def write_p_values(config, backup_name):
    """Write e7_pvalues.csv and fill p_value and n_permutations in summary.csv."""
    results = Path(config["paths"]["results"])
    path = results / "summary.csv"
    # read as text, so that every other cell is written back exactly as it was
    summary = pd.read_csv(path, dtype=str, keep_default_na=False)
    chance = summary.drop_duplicates("run").set_index("run")["chance"].astype(float)
    table = collect(config, chance)
    if table.empty:
        return

    backup = results / "backups" / backup_name
    if not backup.exists():
        backup.parent.mkdir(exist_ok=True)
        backup.write_bytes(path.read_bytes())

    for row in table.itertuples():
        cell = (summary["run"] == row.run) & (summary["level"] == row.level)
        summary.loc[cell, ["p_value", "n_permutations"]] = [repr(float(row.p_value)),
                                                            str(row.n_permutations)]
    temporary = path.with_suffix(".tmp")
    summary.to_csv(temporary, index=False)
    os.replace(temporary, path)
    table.to_csv(results / "e7_pvalues.csv", index=False)


def run_all(table, config, problems, models, n_shuffles, n_jobs):
    """Every model on every problem; p-values are updated after each finished result."""
    if not 1 <= n_shuffles <= config["permutation"]["n"]:
        raise SystemExit(f"--shuffles must be between 1 and {config['permutation']['n']}.")

    summary = pd.read_csv(Path(config["paths"]["results"]) / "summary.csv")
    wanted = [(problem, model) for model in models for problem in problems]
    missing = [run_name(*pair, config) for pair in wanted
               if run_name(*pair, config) not in set(summary["run"])]
    if missing:
        raise SystemExit("STOPPED. These results are not in summary.csv yet (E5, M8): "
                         + ", ".join(missing))

    backup_name = f"summary_before_e7_{time.strftime('%Y%m%d_%H%M%S')}.csv"
    for problem, model in wanted:
        run_shuffles(table, problem, model, config, n_shuffles, n_jobs)
        write_p_values(config, backup_name)


def main():
    config = yaml.safe_load(Path("configs/default.yaml").read_text(encoding="utf-8"))
    parser = argparse.ArgumentParser(description="E7: permutation test on the main results.")
    parser.add_argument("--problems", nargs="+", default=PROBLEMS, choices=PROBLEMS)
    parser.add_argument("--models", nargs="+", default=MODELS, choices=MODELS)
    parser.add_argument("--shuffles", type=int, default=config["permutation"]["n"])
    parser.add_argument("--jobs", type=int, default=max(1, os.cpu_count() - 2),
                        help="shuffles computed at the same time")
    args = parser.parse_args()

    run_all(pd.read_parquet(table_path(config)), config, args.problems, args.models,
            args.shuffles, args.jobs)


if __name__ == "__main__":
    main()
