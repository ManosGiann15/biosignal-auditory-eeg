"""Example figure in the shared style (task M1). Uses SYNTHETIC numbers only.

Run from the repo root:  python -m scripts.example_figure
Writes docs/figures/style_example.png, so the team can see the style without running code.
"""

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Patch

from src.figure_style import (
    CONDITION_COLORS,
    CONDITION_LABELS,
    CONDUCTION_COLORS,
    CONDUCTION_HATCHES,
    CONDUCTION_LABELS,
    FULL_WIDTH,
    ROOT,
    add_chance_line,
    save_figure,
    use_style,
)

SEED = 42
N_SUBJECTS = 20
MUSIC = ["native", "non_native", "neutral"]


def main():
    rng = np.random.default_rng(SEED)
    use_style()
    fig, (ax_bar, ax_pair) = plt.subplots(1, 2, figsize=(FULL_WIDTH, 2.8))

    # Left: a grouped bar chart, music type on the x-axis, one bar per conduction method.
    x = np.arange(len(MUSIC))
    width = 0.38
    for i, conduction in enumerate(["in_ear", "bone"]):
        means = rng.uniform(0.15, 0.30, len(MUSIC))
        sds = rng.uniform(0.03, 0.06, len(MUSIC))
        ax_bar.bar(
            x + (i - 0.5) * width,
            means,
            width,
            yerr=sds,
            color=[CONDITION_COLORS[m] for m in MUSIC],
            edgecolor="black",
            linewidth=0.6,
            hatch=CONDUCTION_HATCHES[conduction],
            error_kw={"elinewidth": 0.8},
        )
    # Bar colours show music type, so the legend shows only the hatch (white boxes).
    handles = [
        Patch(facecolor="white", edgecolor="black", hatch=CONDUCTION_HATCHES[c],
              label=CONDUCTION_LABELS[c])
        for c in ["in_ear", "bone"]
    ]
    ax_bar.set_xticks(x, [CONDITION_LABELS[m].replace(" ", "\n") for m in MUSIC])
    ax_bar.set_ylim(0, 0.45)
    ax_bar.set_ylabel("Relative alpha power")
    ax_bar.set_title("Bar plot")
    ax_bar.legend(handles=handles, ncols=2, loc="upper center")

    # Right: paired per-subject accuracies, (b) in-ear vs (c) bone, with the chance line.
    acc_b = np.clip(rng.normal(0.40, 0.08, N_SUBJECTS), 0, 1)
    acc_c = np.clip(acc_b + rng.normal(-0.03, 0.06, N_SUBJECTS), 0, 1)
    for b, c in zip(acc_b, acc_c):
        ax_pair.plot([0, 1], [b, c], color="0.75", linewidth=0.8, zorder=2)
    ax_pair.scatter(np.zeros(N_SUBJECTS), acc_b, color=CONDUCTION_COLORS["in_ear"], zorder=3)
    ax_pair.scatter(np.ones(N_SUBJECTS), acc_c, color=CONDUCTION_COLORS["bone"], zorder=3)
    add_chance_line(ax_pair, "b")
    ax_pair.set_xticks([0, 1], ["(b) In-ear", "(c) Bone"])
    ax_pair.set_xlim(-0.4, 1.4)
    ax_pair.set_ylim(0, 1)
    ax_pair.set_ylabel("Accuracy per subject")
    ax_pair.set_title("Paired plot")
    ax_pair.legend(loc="upper right")

    fig.suptitle("Style example (synthetic data)")
    paths = save_figure(fig, "style_example", folder=ROOT / "docs" / "figures", close=True)
    print("Saved:", *paths)


if __name__ == "__main__":
    main()
