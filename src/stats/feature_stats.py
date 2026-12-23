"""F9: per-feature statistics across subjects, without a classifier.

    python -m src.stats.feature_stats

Follows docs/analysis_plan.md, Section 4. Needs the feature table of F7
(python -m src.features.build).

Steps, in the same order as the classification code:
1. Leave out the recordings listed in `exclude_recordings` of the config.
2. Rest normalisation (D6), if the config has it on.
3. One value per subject per condition: the mean of the recording means.
4. One test per feature: Wilcoxon signed-rank for (a), Friedman for (b) and (c).
5. Benjamini-Hochberg FDR over all features, separately for each problem.
6. (b) and (c): for features with q < 0.05, pairwise Wilcoxon tests
   between the music types, Holm-corrected within each feature.

Writes results/feature_stats/<problem>.csv (INTERFACES B5) and, for (b) and (c),
results/feature_stats/<problem>_pairwise.csv.

scikit-learn is not needed, so this also runs where it is blocked.
"""

import argparse
from itertools import combinations
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import false_discovery_control, friedmanchisquare, wilcoxon

from src.features.build import table_path
from src.features.spectral import PROJECT_ROOT, CONFIG_PATH, load_config
from src.preprocess.normalization import normalise_features
from src.stats.paired import holm, rank_biserial

ALPHA = 0.05

# Experiment -> class, and class names (INTERFACES B1)
PROBLEMS = {
    "a": {
        "classes": {5: 0, 6: 0, 7: 0, 8: 1, 9: 1, 10: 1},
        "names": ["in_ear", "bone"],
        "test": "wilcoxon",
    },
    "b": {
        "classes": {5: 0, 6: 1, 7: 2},
        "names": ["native", "non_native", "neutral"],
        "test": "friedman",
    },
    "c": {
        "classes": {8: 0, 9: 1, 10: 2},
        "names": ["native", "non_native", "neutral"],
        "test": "friedman",
    },
}


# ==================================================
# 1. One value per subject per condition
# ==================================================

def drop_excluded(table, config):
    """Table without the recordings listed in config["exclude_recordings"].

    Same rule as src.evaluate.experiment.drop_excluded, copied here so that
    this module does not need scikit-learn.
    """
    excluded = {tuple(r) for r in config.get("exclude_recordings", [])}
    recordings = zip(table["subject"], table["experiment"], table["session"])

    return table[[r not in excluded for r in recordings]]


def subject_values(table, problem, columns):
    """Array (n_classes, n_subjects, n_features) and the subject ids.

    Every recording is averaged first, then the recordings of a class, so each
    music type counts equally. Subjects without every class are left out.
    """
    classes = PROBLEMS[problem]["classes"]
    rows = table[table["experiment"].isin(classes)]

    per_recording = rows.groupby(["subject", "experiment"])[columns].mean()
    per_recording = per_recording.reset_index().copy()
    per_recording["class"] = per_recording["experiment"].map(classes)

    per_class = per_recording.groupby(["class", "subject"])[columns].mean()

    n_classes = len(PROBLEMS[problem]["names"])
    subjects = sorted(
        set.intersection(*(
            set(per_class.loc[k].index) for k in range(n_classes)
        ))
    )

    values = np.stack([
        per_class.loc[k].loc[subjects].to_numpy() for k in range(n_classes)
    ])

    return values, subjects


# ==================================================
# 2. Tests for one feature
# ==================================================

def wilcoxon_test(first, second):
    """Wilcoxon signed-rank test on second - first.

    Effect size: matched-pairs rank-biserial correlation, positive when
    `second` is higher.
    """
    difference = second - first

    if np.all(difference == 0):
        return 0.0, 1.0, 0.0

    result = wilcoxon(difference)

    return result.statistic, result.pvalue, rank_biserial(difference)


def friedman_test(groups):
    """Friedman test across the classes. Effect size: Kendall's W."""

    # All values equal in every subject: nothing to test
    if all(np.array_equal(groups[0], g) for g in groups[1:]):
        return 0.0, 1.0, 0.0

    n_subjects, n_classes = len(groups[0]), len(groups)
    result = friedmanchisquare(*groups)
    kendall_w = result.statistic / (n_subjects * (n_classes - 1))

    return result.statistic, result.pvalue, kendall_w


# ==================================================
# 3. One problem
# ==================================================

def feature_statistics(values, columns, problem):
    """One row per feature: test, p, FDR q, effect size and class means."""

    names = PROBLEMS[problem]["names"]
    test = PROBLEMS[problem]["test"]
    rows = []

    for i, feature in enumerate(columns):

        groups = [values[k][:, i] for k in range(len(names))]

        if test == "wilcoxon":
            statistic, p, effect = wilcoxon_test(groups[0], groups[1])
        else:
            statistic, p, effect = friedman_test(groups)

        row = {
            "feature": feature,
            "test": test,
            "statistic": statistic,
            "p": p,
            "effect_size": effect,
        }
        for k, group in enumerate(groups):
            row[f"mean_class{k}"] = group.mean()

        rows.append(row)

    table = pd.DataFrame(rows)
    table.insert(4, "q_fdr", false_discovery_control(table["p"], method="bh"))

    # mean_class2 stays empty for two classes (INTERFACES B5)
    if len(names) == 2:
        table["mean_class2"] = np.nan

    return table


def pairwise_tests(values, columns, problem, statistics):
    """Pairwise Wilcoxon tests for the features with q < 0.05 (Friedman only).

    Holm correction across the three pairs of each feature.
    """
    names = PROBLEMS[problem]["names"]
    significant = statistics.loc[statistics["q_fdr"] < ALPHA, "feature"]
    rows = []

    for feature in significant:

        i = columns.index(feature)
        results = []

        for first, second in combinations(range(len(names)), 2):

            statistic, p, effect = wilcoxon_test(
                values[first][:, i], values[second][:, i]
            )
            results.append((first, second, statistic, p, effect))

        p_holm = holm([r[3] for r in results])

        for (first, second, statistic, p, effect), corrected in zip(
            results, p_holm
        ):
            rows.append({
                "feature": feature,
                "comparison": f"{names[second]} - {names[first]}",
                "statistic": statistic,
                "p": p,
                "p_holm": corrected,
                "effect_size": effect,
            })

    return pd.DataFrame(
        rows,
        columns=[
            "feature", "comparison", "statistic", "p", "p_holm", "effect_size"
        ],
    )


def analyse(table, problem, columns):
    """Statistics (and pairwise tests) of one problem on a prepared table."""

    values, subjects = subject_values(table, problem, columns)
    statistics = feature_statistics(values, columns, problem)

    if PROBLEMS[problem]["test"] == "friedman":
        pairwise = pairwise_tests(values, columns, problem, statistics)
    else:
        pairwise = None

    return statistics, pairwise, subjects


# ==================================================
# 4. Run
# ==================================================

def prepare(table, config):
    """Excluded recordings out, then rest normalisation (if on)."""

    table = drop_excluded(table, config)
    columns = [c for c in table.columns if "__" in c]

    return normalise_features(table, columns, config), columns


def main():
    parser = argparse.ArgumentParser(description="Per-feature statistics.")
    parser.add_argument("--config", default=CONFIG_PATH, type=Path)
    args = parser.parse_args()

    config = load_config(args.config)
    path = table_path(config)

    if not path.exists():
        raise FileNotFoundError(
            f"{path} not found. Run: python -m src.features.build"
        )

    table, columns = prepare(pd.read_parquet(path), config)
    normalised = config["features"]["rest_normalise"]

    output = PROJECT_ROOT / config["paths"]["results"] / "feature_stats"
    output.mkdir(parents=True, exist_ok=True)

    print(f"Features: {len(columns)}  |  rest normalisation: {normalised}")

    for problem in PROBLEMS:

        statistics, pairwise, subjects = analyse(table, problem, columns)
        statistics.to_csv(output / f"{problem}.csv", index=False)

        if pairwise is not None:
            pairwise.to_csv(output / f"{problem}_pairwise.csv", index=False)

        significant = statistics[statistics["q_fdr"] < ALPHA]
        families = (
            significant["feature"].str.split("__").str[0]
            .value_counts().to_dict()
        )

        print(f"\nProblem ({problem}): {len(subjects)} subjects, "
              f"{PROBLEMS[problem]['test']}")
        print(f"  q < {ALPHA}: {len(significant)} of {len(statistics)} features")
        print(f"  by family: {families}")

        top = statistics.nsmallest(5, "p")[
            ["feature", "p", "q_fdr", "effect_size"]
        ]
        print(top.to_string(index=False, float_format="%.4f"))

    print(f"\nSaved in: {output}")


if __name__ == "__main__":
    main()
