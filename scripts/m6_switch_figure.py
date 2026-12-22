"""M6 figure: what EMD and rest normalisation change, per problem and classifier.

Reads results/ablations/switch_ablation.csv (written by scripts/switch_ablation.py) and
plots, for each switch, the mean change in window-level accuracy when the switch is
turned on (on - off) with its 95% bootstrap CI, one marker per classifier.

Run from the repo root:  py -m scripts.m6_switch_figure
Writes results/figures/ablations/m6_switches.png
"""

import argparse

import matplotlib.pyplot as plt
import pandas as pd

from src.figure_style import (FULL_WIDTH, MODEL_LABELS, MODEL_MARKERS, PROBLEM_LABELS,
                              save_figure, use_style)

SWITCH_TITLES = {"emd": "EMD (off \u2192 on)",
                 "rest_normalisation": "Rest normalisation (off \u2192 on)"}
MODELS = ["logreg", "lda", "svm", "rf", "knn"]
PROBLEMS = ["a", "b", "c"]


def plot_switches(table, level="window"):
    """One panel per switch: change in accuracy (percentage points) with 95% CI."""
    use_style()
    data = table[table["level"] == level]
    fig, axes = plt.subplots(1, len(SWITCH_TITLES), figsize=(FULL_WIDTH, 3.2), sharey=True)
    offsets = {m: (i - 2) * 0.12 for i, m in enumerate(MODELS)}  # spread the classifiers
    for ax, (switch, title) in zip(axes, SWITCH_TITLES.items()):
        for model in MODELS:
            rows = data[(data["switch"] == switch) & (data["model"] == model)]
            rows = rows.set_index("problem").loc[PROBLEMS]
            x = [i + offsets[model] for i in range(len(PROBLEMS))]
            diff = 100 * rows["mean_diff"]
            ax.errorbar(x, diff, yerr=[diff - 100 * rows["ci_low"], 100 * rows["ci_high"] - diff],
                        fmt=MODEL_MARKERS[model], color="black", markersize=4, capsize=2,
                        linewidth=0.8, label=MODEL_LABELS[model])
        ax.axhline(0, color="0.6", linewidth=0.8)
        labels = [PROBLEM_LABELS[p].replace(") ", ")\n", 1) for p in PROBLEMS]  # 2 lines
        ax.set_xticks(range(len(PROBLEMS)), labels, fontsize=7)
        ax.set_title(title, fontsize=8)
    axes[0].set_ylabel(f"Change in {level}-level accuracy\n(percentage points, 95% CI)")
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="outside lower center", ncol=len(MODELS), fontsize=7)
    return fig


def main():
    parser = argparse.ArgumentParser(description="M6 figure: EMD and rest normalisation.")
    parser.add_argument("--table", default="results/ablations/switch_ablation.csv")
    parser.add_argument("--level", default="window", choices=["window", "recording"])
    args = parser.parse_args()

    fig = plot_switches(pd.read_csv(args.table), args.level)
    name = "m6_switches" + ("" if args.level == "window" else "_recording")
    print("Saved:", save_figure(fig, name, folder="ablations")[0])


if __name__ == "__main__":
    main()