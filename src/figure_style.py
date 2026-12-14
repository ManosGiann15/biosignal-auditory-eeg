"""Shared figure style for every figure in the report (task M1, owner: MAT).

Use it at the top of any script or notebook that makes figures:

    import matplotlib.pyplot as plt
    from src.figure_style import use_style, save_figure, CONDITION_COLORS

    use_style()
    fig, ax = plt.subplots()
    ax.bar(["native", "non_native"], [1, 2],
           color=[CONDITION_COLORS["native"], CONDITION_COLORS["non_native"]])
    save_figure(fig, "my_figure", folder="features")   # -> results/figures/features/my_figure.png

Colours come from the Okabe & Ito (2008) palette, which stays distinguishable for the
common types of colour blindness. Each colour has one meaning in the whole report:
music type has its own colours, conduction has its own colours, and rest is grey.
"""

from pathlib import Path

import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]
STYLE_FILE = ROOT / "configs" / "figure.mplstyle"
FIGURE_DIR = ROOT / "results" / "figures"

# Figure widths in inches. Full width = text width of A4 with 2.5 cm margins.
FULL_WIDTH = 6.3
HALF_WIDTH = 3.1

# Okabe & Ito (2008) colour-blind-safe palette.
OKABE_ITO = {
    "black": "#000000",
    "orange": "#E69F00",
    "sky_blue": "#56B4E9",
    "bluish_green": "#009E73",
    "yellow": "#F0E442",
    "blue": "#0072B2",
    "vermillion": "#D55E00",
    "reddish_purple": "#CC79A7",
}

# One fixed colour per `condition` value (see docs/INTERFACES.md, B1).
CONDITION_COLORS = {
    "rest_open": "#BBBBBB",
    "rest_closed": "#555555",
    "native": OKABE_ITO["orange"],
    "non_native": OKABE_ITO["blue"],
    "neutral": OKABE_ITO["bluish_green"],
}

CONDITION_LABELS = {
    "rest_open": "Rest, eyes open",
    "rest_closed": "Rest, eyes closed",
    "native": "Native song",
    "non_native": "Non-native song",
    "neutral": "Neutral music",
}

# Conduction method. In bar plots, bone conduction is also hatched and in line plots
# dashed, so the two can be told apart even in black-and-white print.
CONDUCTION_COLORS = {
    "in_ear": OKABE_ITO["sky_blue"],
    "bone": OKABE_ITO["vermillion"],
}
CONDUCTION_LABELS = {"in_ear": "In-ear", "bone": "Bone conduction"}
CONDUCTION_HATCHES = {"in_ear": "", "bone": "///"}
CONDUCTION_LINESTYLES = {"in_ear": "-", "bone": "--"}

# Experiment number -> (condition, conduction), as in docs/INTERFACES.md, B1.
EXPERIMENTS = {
    1: ("rest_open", None),
    2: ("rest_closed", None),
    5: ("native", "in_ear"),
    6: ("non_native", "in_ear"),
    7: ("neutral", "in_ear"),
    8: ("native", "bone"),
    9: ("non_native", "bone"),
    10: ("neutral", "bone"),
}

# Problems. (b) is the in-ear problem and (c) the bone one, so they reuse the conduction
# colours; this keeps the (b) vs (c) figures consistent with the rest of the report.
PROBLEM_COLORS = {
    "a": OKABE_ITO["black"],
    "b": CONDUCTION_COLORS["in_ear"],
    "c": CONDUCTION_COLORS["bone"],
    "control": "#888888",
    "drift": "#888888",
}
PROBLEM_LABELS = {
    "a": "(a) In-ear vs bone",
    "b": "(b) Music type, in-ear",
    "c": "(c) Music type, bone",
    "control": "Control: eyes open vs closed",
    "drift": "Drift: rest session 1 vs 3",
}
CHANCE_LEVELS = {"a": 1 / 2, "b": 1 / 3, "c": 1 / 3, "control": 1 / 2, "drift": 1 / 2}

# Classifiers are told apart by marker, so that colour always keeps its meaning above.
MODEL_MARKERS = {"logreg": "o", "lda": "s", "svm": "^", "rf": "D", "knn": "v"}
MODEL_LABELS = {
    "logreg": "Logistic regression",
    "lda": "LDA",
    "svm": "SVM (RBF)",
    "rf": "Random forest",
    "knn": "k nearest neighbours",
}


def use_style():
    """Apply the shared style to every figure made after this call."""
    plt.style.use(STYLE_FILE)


def experiment_color(experiment):
    """Colour of an experiment number (1, 2, 5-10): the colour of its condition."""
    condition, _ = EXPERIMENTS[experiment]
    return CONDITION_COLORS[condition]


def experiment_label(experiment):
    """Readable label of an experiment number, e.g. 8 -> 'Native song, bone conduction'."""
    condition, conduction = EXPERIMENTS[experiment]
    if conduction is None:
        return CONDITION_LABELS[condition]
    return f"{CONDITION_LABELS[condition]}, {CONDUCTION_LABELS[conduction].lower()}"


def add_chance_line(ax, problem, label="Chance"):
    """Draw a dotted horizontal line at the chance level of a problem ('a', 'b', ...)."""
    return ax.axhline(
        CHANCE_LEVELS[problem], color="0.3", linestyle=":", linewidth=1, label=label, zorder=1
    )


def save_figure(fig, name, folder=None, formats=("png",), close=False):
    """Save `fig` as results/figures/[folder/]name.<format> at 300 dpi.

    Returns the list of saved paths. Use formats=("png", "pdf") if the report needs vector
    figures. `folder` may also be an absolute path, e.g. for figures that go in docs/.
    """
    out_dir = FIGURE_DIR if folder is None else FIGURE_DIR / folder
    out_dir.mkdir(parents=True, exist_ok=True)
    paths = []
    for fmt in formats:
        path = out_dir / f"{name}.{fmt}"
        fig.savefig(path)
        paths.append(path)
    if close:
        plt.close(fig)
    return paths
