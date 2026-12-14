"""M5: window length and overlap ablation, as one table and one figure.

Reads the comparison table of the ablation runner (M4) and keeps the window ablations.
Main comparison at recording level, because the number of windows differs between
settings (docs/analysis_plan.md, Section 5.1).

    py -m scripts.window_ablation results/ablations/comparison.csv
"""

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
import yaml
from matplotlib.lines import Line2D

from src.ablation import apply_changes
from src.figure_style import (
    FULL_WIDTH,
    MODEL_LABELS,
    MODEL_MARKERS,
    PROBLEM_LABELS,
    add_chance_line,
    save_figure,
    use_style,
)

OVERLAP_LINESTYLES = {0.0: "--", 0.5: "-"}


def window_settings(plan, config):
    """Window length and overlap of every ablation that changes only the window.

    The values are read from configs/ablations.yaml, so they cannot drift apart from it.
    The default ablation is included: it is the 4 s, 50% setting.
    """
    settings = {}
    for name, changes in plan["ablations"].items():
        changes = changes or {}
        if set(changes) <= {"window"}:
            window = apply_changes(config, changes)["window"]
            settings[name] = (window["length_s"], window["overlap"])
    return settings



def window_table(comparison, settings, level="recording"):
    """Rows: window length x overlap. Columns: problem x model. Values: accuracy mean ± SD."""
    rows = comparison[(comparison["level"] == level)
                      & comparison["ablation"].isin(settings)].copy()
    rows["length_s"] = rows["ablation"].map(lambda name: settings[name][0])
    rows["overlap"] = rows["ablation"].map(lambda name: settings[name][1])
    rows["accuracy"] = (rows["accuracy_mean"].map("{:.3f}".format) + " ± "
                        + rows["accuracy_sd"].map("{:.3f}".format))
    table = rows.pivot_table(index=["length_s", "overlap"], columns=["problem", "model"],
                             values="accuracy", aggfunc="first")
    return table.sort_index()



def window_figure(comparison, settings, level="recording"):
    """Accuracy against window length: one panel per problem.

    Line style shows the overlap, marker shows the classifier. Classifiers are shifted a
    little to the side so their error bars do not hide each other.
    """
    rows = comparison[(comparison["level"] == level)
                      & comparison["ablation"].isin(settings)].copy()
    rows["length_s"] = rows["ablation"].map(lambda name: settings[name][0])
    rows["overlap"] = rows["ablation"].map(lambda name: settings[name][1])

    problems = sorted(rows["problem"].unique())
    models = sorted(rows["model"].unique())
    overlaps = sorted(rows["overlap"].unique())
    shift = {model: 0.12 * (i - (len(models) - 1) / 2) for i, model in enumerate(models)}

    fig, axes = plt.subplots(1, len(problems), figsize=(FULL_WIDTH, 2.8),
                             sharey=True, squeeze=False)
    for ax, problem in zip(axes[0], problems):
        for (model, overlap), line in rows[rows["problem"] == problem].groupby(["model", "overlap"]):
            line = line.sort_values("length_s")
            ax.errorbar(line["length_s"] + shift[model], line["accuracy_mean"],
                        yerr=line["accuracy_sd"], color="black",
                        marker=MODEL_MARKERS.get(model, "o"),
                        linestyle=OVERLAP_LINESTYLES.get(overlap, ":"))
        add_chance_line(ax, problem)
        ax.set_title(PROBLEM_LABELS.get(problem, problem))
        ax.set_xticks(sorted(rows["length_s"].unique()))
        ax.set_xlabel("Window length (s)")
        ax.set_ylim(0, 1)
    axes[0][0].set_ylabel(f"Accuracy ({level} level)")

    handles = [Line2D([], [], color="black", marker=MODEL_MARKERS.get(m, "o"), linestyle="",
                      label=MODEL_LABELS.get(m, m)) for m in models]
    handles += [Line2D([], [], color="black", linestyle=OVERLAP_LINESTYLES.get(o, ":"),
                       label=f"{o:.0%} overlap") for o in overlaps]
    handles += [Line2D([], [], color="0.3", linestyle=":", label="Chance")]
    fig.legend(handles=handles, loc="outside lower center", ncols=len(handles))
    return fig



def main():
    parser = argparse.ArgumentParser(description="M5: window ablation table and figure.")
    parser.add_argument("comparison", help="comparison.csv of the ablation runner (M4)")
    parser.add_argument("--plan", default="configs/ablations.yaml")
    parser.add_argument("--config", default="configs/default.yaml")
    parser.add_argument("--out", help="output folder, instead of results/figures/ablations")
    args = parser.parse_args()

    plan = yaml.safe_load(Path(args.plan).read_text(encoding="utf-8"))
    config = yaml.safe_load(Path(args.config).read_text(encoding="utf-8"))
    comparison = pd.read_csv(args.comparison)
    settings = window_settings(plan, config)

    table = window_table(comparison, settings)
    print(table.to_string())

    out = Path(args.out) if args.out else Path("results") / "figures" / "ablations"
    out.mkdir(parents=True, exist_ok=True)
    table.to_csv(out / "window_ablation.csv")

    use_style()
    fig = window_figure(comparison, settings)
    paths = save_figure(fig, "window_ablation", folder=out.resolve(), close=True)
    print("Saved:", out / "window_ablation.csv", *paths)


if __name__ == "__main__":
    main()
