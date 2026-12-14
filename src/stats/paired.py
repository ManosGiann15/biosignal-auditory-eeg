"""Paired comparison of (b) vs (c) accuracy (tasks M3 and M9, owner: MAT).

For each subject we have the accuracy in problem (b) (in-ear) and in problem (c) (bone).
We test whether the per-subject differences (c - b) are systematically above or below zero.
Choices follow docs/analysis_plan.md, Section 2.
"""

import numpy as np
import pandas as pd
from scipy.stats import rankdata, wilcoxon


def load_accuracy(path, level="window"):
    """Read a per-subject score file (INTERFACES.md, B5) and return accuracy per subject."""
    table = pd.read_csv(path)
    table = table[table["level"] == level]
    return table.set_index("subject")["accuracy"].sort_index()


def rank_biserial(diff):
    """Effect size of the Wilcoxon test, from -1 to +1.

    +1: every subject is higher in (c). -1: every subject is higher in (b). 0: no difference.
    Zero differences are left out, as in the Wilcoxon test.
    """
    diff = np.asarray(diff, dtype=float)
    diff = diff[diff != 0]
    ranks = rankdata(np.abs(diff))
    t_plus = ranks[diff > 0].sum()
    t_minus = ranks[diff < 0].sum()
    return (t_plus - t_minus) / (t_plus + t_minus)

    

def bootstrap_ci(diff, n_boot=10_000, seed=42, level=0.95):
    """Confidence interval of the mean difference, by resampling subjects with replacement."""
    diff = np.asarray(diff, dtype=float)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(diff), size=(n_boot, len(diff)))
    means = diff[idx].mean(axis=1)
    alpha = (1 - level) / 2
    low, high = np.quantile(means, [alpha, 1 - alpha])
    return low, high


def paired_test(acc_b, acc_c, n_boot=10_000, seed=42):
    """Wilcoxon signed-rank test (two-sided), effect size and bootstrap CI for (c) - (b)."""
    acc_b = np.asarray(acc_b, dtype=float)
    acc_c = np.asarray(acc_c, dtype=float)
    diff = acc_c - acc_b
    if np.all(diff == 0):
        # No subject changed, so there is nothing to test (scipy returns nan here).
        statistic, p_value, effect = 0.0, 1.0, 0.0
    else:
        result = wilcoxon(diff)
        statistic, p_value, effect = result.statistic, result.pvalue, rank_biserial(diff)
    ci_low, ci_high = bootstrap_ci(diff, n_boot, seed)
    return {
        "n_subjects": len(diff),
        "mean_b": acc_b.mean(),
        "mean_c": acc_c.mean(),
        "mean_diff": diff.mean(),
        "ci_low": ci_low,
        "ci_high": ci_high,
        "statistic": statistic,
        "p_value": p_value,
        "rank_biserial": effect,
    }

    

def holm(p_values):
    """Holm correction: adjusted p-values for several tests (e.g. one per classifier)."""
    p = np.asarray(p_values, dtype=float)
    m = len(p)
    order = np.argsort(p)
    adjusted = np.empty(m)
    running_max = 0.0
    for rank, i in enumerate(order):
        value = min(1.0, (m - rank) * p[i])
        running_max = max(running_max, value)
        adjusted[i] = running_max
    return adjusted
    