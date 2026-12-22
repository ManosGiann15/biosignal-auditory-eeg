"""M7: feature importance on the held-out subject, per problem (src/importance.py).

For each problem, the model is trained as in the main results (main settings, nested
LOSO CV) and every feature is shuffled on the left-out subject. Writes, per problem:
  results/importance/<problem>__<model>__per_subject.csv  (subject x feature drops)
  results/importance/<problem>__<model>__ranking.csv      (median, IQR, top-10 share)
  results/figures/importance/m7_<problem>__<model>.png    (top 15 with spread)

Run from the repo root:
    py -m scripts.m7_importance                     (logistic regression, a b c)
    py -m scripts.m7_importance --model rf --problems c
"""

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
import yaml

from src.features.build import table_path
from src.figure_style import (FULL_WIDTH, MODEL_LABELS, PROBLEM_LABELS, save_figure,
                              use_style)
from src.importance import held_out_importance, problem_data, rank_features
from src.models.pipeline import build


def run_problem(table, problem, model, config, n_repeats=10, features="all"):
    """Per-subject importance and the ranking for one problem."""
    rows, y, columns = problem_data(table, problem, features, config)
    pipeline, grid = build(model, config)
    importance = held_out_importance(rows[columns], y, rows["subject"], pipeline, grid,
                                     config["cv"], n_repeats=n_repeats, seed=config["seed"])
    ranked = rank_features(importance, columns)
    importance["feature"] = [columns[j] for j in importance["feature"]]  # names for the CSV
    return importance, ranked


def plot_ranking(ranked, problem, model, accuracy, top=15):
    """Top features: median accuracy drop with the 25-75% range across subjects."""
    use_style()
    best = ranked.head(top).iloc[::-1]  # most important at the top
    fig, ax = plt.subplots(figsize=(FULL_WIDTH, 0.22 * top + 1.0))
    positions = range(len(best))
    ax.errorbar(best["median"], positions,
                xerr=[best["median"] - best["q25"], best["q75"] - best["median"]],
                fmt="o", color="black", capsize=2)
    ax.axvline(0, color="0.6", linewidth=0.8)
    ax.set_yticks(list(positions), best.index, fontsize=7)
    ax.set_xlabel("Accuracy drop when the feature is shuffled\n"
                  "(median and 25-75% range across left-out subjects)")
    ax.set_title(f"{PROBLEM_LABELS[problem]}, {MODEL_LABELS[model]} "
                 f"(held-out accuracy {accuracy:.1%})", fontsize=8)
    return fig


def main():
    parser = argparse.ArgumentParser(description="M7: permutation feature importance.")
    parser.add_argument("--problems", nargs="+", default=["a", "b", "c"])
    parser.add_argument("--model", default="logreg")
    parser.add_argument("--repeats", type=int, default=10, help="shuffles per feature")
    args = parser.parse_args()

    config = yaml.safe_load(Path("configs/default.yaml").read_text(encoding="utf-8"))
    table = pd.read_parquet(table_path(config))
    out = Path(config["paths"]["results"]) / "importance"
    out.mkdir(parents=True, exist_ok=True)

    for problem in args.problems:
        print(f"Problem {problem}, {args.model} ...", flush=True)
        importance, ranked = run_problem(table, problem, args.model, config, args.repeats)
        name = f"{problem}__{args.model}"
        importance.to_csv(out / f"{name}__per_subject.csv", index=False)
        ranked.to_csv(out / f"{name}__ranking.csv")

        accuracy = importance.groupby("subject")["baseline"].first().mean()
        print(f"  held-out accuracy (window level): {accuracy:.3f}")
        print(ranked.head(10).round(4).to_string())
        fig = plot_ranking(ranked, problem, args.model, accuracy)
        print("  Saved:", save_figure(fig, f"m7_{name}", folder="importance")[0])


if __name__ == "__main__":
    main()