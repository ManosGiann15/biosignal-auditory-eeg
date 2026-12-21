"""M9: (b) vs (c) on real results (docs/analysis_plan.md, Section 2.1).

For each classifier: each subject's window-level accuracy in (b) (in-ear) and in (c)
(bone conduction), the paired test of M3 on (c) - (b), and Holm correction across the
five classifiers. Recording-level accuracy is reported but not tested (Section 2.1).
Subjects are matched by id: subject 6 has no (c) because s06_ex10 is excluded, so the
comparison uses the subjects present in both problems (19).

The per-subject score files can come from the E5 runs or from the default ablation,
which uses exactly the same settings:

    py -m scripts.m9_b_vs_c                                   (E5 files in results/)
    py -m scripts.m9_b_vs_c --folder results/ablations --tag default

Writes results/m9_b_vs_c.csv and two paired plots, one per level:
results/figures/m9_b_vs_c_window.png and results/figures/m9_b_vs_c_recording.png.
"""

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd

from src.figure_style import (
    MODEL_LABELS,
    PROBLEM_COLORS,
    add_chance_line,
    save_figure,
    use_style,
)
from src.stats.paired import holm, load_accuracy, paired_test

MODELS = ["logreg", "lda", "svm", "rf", "knn"]


def score_file(folder, problem, model, norm, tag):
    name = f"{problem}__all__{model}__{norm}" + (f"__{tag}" if tag else "")
    return Path(folder) / f"{name}.csv"


def paired_accuracy(folder, model, norm, tag, level):
    """Accuracy per subject in (b) and (c), only for subjects present in both."""
    acc_b = load_accuracy(score_file(folder, "b", model, norm, tag), level)
    acc_c = load_accuracy(score_file(folder, "c", model, norm, tag), level)
    both = acc_b.index.intersection(acc_c.index)
    return acc_b.loc[both], acc_c.loc[both], sorted(set(acc_b.index) ^ set(acc_c.index))


def compare(folder, norm="rest", tag="", models=MODELS):
    """One row per classifier: window-level test (Holm-corrected) + recording-level means.

    Returns the table and, per level, each classifier's paired accuracies (for the plots).
    """
    rows, pairs = [], {"window": {}, "recording": {}}
    for model in models:
        acc_b, acc_c, dropped = paired_accuracy(folder, model, norm, tag, "window")
        result = paired_test(acc_b, acc_c)
        rec_b, rec_c, _ = paired_accuracy(folder, model, norm, tag, "recording")
        rows.append({"model": model, **result,
                     "subjects_dropped": " ".join(map(str, dropped)),
                     "recording_mean_b": rec_b.mean(), "recording_mean_c": rec_c.mean()})
        pairs["window"][model] = (acc_b, acc_c)
        pairs["recording"][model] = (rec_b, rec_c)
    table = pd.DataFrame(rows)
    table.insert(table.columns.get_loc("p_value") + 1, "p_holm", holm(table["p_value"]))
    return table, pairs


def plot(pairs, table, level):
    """One panel per classifier: each subject's (b) and (c) accuracy joined by a line.

    The p-value in the title is the window-level test; recording level is not tested
    (analysis plan, Section 2.1), so its panels show the data only.
    """
    use_style()
    fig, axes = plt.subplots(1, len(pairs), figsize=(6.3, 2.6), sharey=True)
    for ax, (model, (acc_b, acc_c)) in zip(axes, pairs.items()):
        for b, c in zip(acc_b, acc_c):
            ax.plot([0, 1], [b, c], color="0.6", linewidth=0.7, marker="o", markersize=2.5)
        ax.plot([0, 1], [acc_b.mean(), acc_c.mean()], color="black", linewidth=2,
                marker="s", markersize=4, label="Mean")
        ax.scatter([0], [acc_b.mean()], color=PROBLEM_COLORS["b"], zorder=3, s=25)
        ax.scatter([1], [acc_c.mean()], color=PROBLEM_COLORS["c"], zorder=3, s=25)
        add_chance_line(ax, "b")
        title = MODEL_LABELS[model]
        if level == "window":
            title += f"\np(Holm) = {table.set_index('model').loc[model, 'p_holm']:.3f}"
        ax.set_title(title, fontsize=8)
        ax.set_xticks([0, 1], ["(b)\nin-ear", "(c)\nbone"])
        ax.set_xlim(-0.35, 1.35)
    axes[0].set_ylabel(f"{level.capitalize()}-level accuracy\n(held-out subject)")
    axes[-1].legend(loc="upper right", fontsize=7)
    return fig


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--folder", default="results", help="folder with the score files")
    parser.add_argument("--tag", default="", help="ablation tag, e.g. 'default'")
    parser.add_argument("--norm", default="rest", choices=["rest", "none"])
    args = parser.parse_args()

    table, pairs = compare(args.folder, args.norm, args.tag)
    out = Path("results") / "m9_b_vs_c.csv"
    out.parent.mkdir(parents=True, exist_ok=True)
    table.to_csv(out, index=False)

    shown = ["model", "n_subjects", "mean_b", "mean_c", "mean_diff", "ci_low", "ci_high",
             "p_value", "p_holm", "rank_biserial", "recording_mean_b", "recording_mean_c"]
    with pd.option_context("display.width", 200):
        print(table[shown].round(3).to_string(index=False))
    if table["subjects_dropped"].str.len().any():
        print("Subjects not in both problems (left out):", table["subjects_dropped"].iloc[0])
    print("Saved:", out)
    for level in ("window", "recording"):
        print("Saved:", save_figure(plot(pairs[level], table, level), f"m9_b_vs_c_{level}")[0])


if __name__ == "__main__":
    main()