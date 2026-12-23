"""Tests for F9: per-feature statistics."""

import numpy as np
import pandas as pd
import pytest

from src.stats.feature_stats import (
    analyse,
    drop_excluded,
    friedman_test,
    prepare,
    wilcoxon_test,
)

COLUMNS = ["fam__A__x", "fam__A__y", "other__B__z"]
CONFIG = {
    "features": {"rest_normalise": True, "rest_experiments": [1, 2]},
    "exclude_recordings": [[6, 10, 0]],
}


def make_table(effect=None, offsets=True, seed=0):
    """20 subjects, rest and music recordings, 3 windows each.

    `effect` maps an experiment to an amount added to the first feature.
    Each subject also gets a personal offset, which rest normalisation must remove.
    """
    rng = np.random.default_rng(seed)
    effect = effect or {}
    rows = []

    for subject in range(1, 21):
        offset = rng.normal(0, 10) if offsets else 0.0

        for experiment, session in [(1, 1), (1, 2), (2, 1), (2, 2)] + [
            (e, 0) for e in range(5, 11)
        ]:
            for window in range(3):
                values = rng.normal(offset, 1, len(COLUMNS))
                values[0] += effect.get(experiment, 0)
                rows.append({
                    "subject": subject, "experiment": experiment,
                    "condition": "x", "session": session, "window": window,
                    **dict(zip(COLUMNS, values)),
                })

    return pd.DataFrame(rows)


def test_wilcoxon_effect_sign_and_size():
    first = np.arange(10, dtype=float)
    statistic, p, effect = wilcoxon_test(first, first + 5)

    assert effect == 1.0 and p < 0.01

    assert wilcoxon_test(first + 5, first)[2] == -1.0


def test_identical_values_give_p_one():
    x = np.arange(10, dtype=float)

    assert wilcoxon_test(x, x)[1] == 1.0
    assert friedman_test([x, x, x])[1] == 1.0


def test_kendall_w_is_one_for_a_perfect_order():
    x = np.arange(10, dtype=float)
    _, p, kendall_w = friedman_test([x, x + 100, x + 200])

    assert kendall_w == pytest.approx(1.0)
    assert p < 0.001


def test_problem_a_finds_planted_bone_effect():
    table = make_table(effect={8: 3, 9: 3, 10: 3})
    table, _ = prepare(table, CONFIG)

    statistics, pairwise, subjects = analyse(table, "a", COLUMNS)
    planted = statistics.set_index("feature").loc["fam__A__x"]

    assert pairwise is None
    assert planted["q_fdr"] < 0.05
    assert planted["effect_size"] > 0.9            # bone is higher
    assert planted["mean_class1"] > planted["mean_class0"]
    assert (statistics.set_index("feature").loc[COLUMNS[1:], "q_fdr"] > 0.05).all()
    assert statistics["mean_class2"].isna().all()
    assert len(subjects) == 20                      # subject 6 keeps both classes


def test_problem_c_pairwise_and_excluded_subject():
    table = make_table(effect={10: 3})              # neutral, bone
    table, _ = prepare(table, CONFIG)

    statistics, pairwise, subjects = analyse(table, "c", COLUMNS)

    # s06_ex10 is excluded, so subject 6 has no complete set
    assert 6 not in subjects and len(subjects) == 19
    assert statistics.set_index("feature").loc["fam__A__x", "q_fdr"] < 0.05

    planted = pairwise[pairwise["feature"] == "fam__A__x"]
    neutral = planted[planted["comparison"].str.startswith("neutral")]

    assert len(planted) == 3
    assert (neutral["p_holm"] < 0.05).all()
    assert (neutral["effect_size"] > 0.9).all()     # neutral is higher


def test_rest_normalisation_is_applied_before_the_statistics():
    table = make_table(offsets=True)
    prepared, columns = prepare(table, CONFIG)

    rest = prepared[prepared["experiment"].isin([1, 2])]
    rest_means = rest.groupby("subject")[columns].mean().to_numpy()

    # each subject's rest is centred on zero, so the personal offsets are gone
    assert np.allclose(rest_means, 0, atol=1e-9)
    assert columns == COLUMNS

    # and the switch in the config is respected
    off = {**CONFIG, "features": {**CONFIG["features"], "rest_normalise": False}}
    unchanged, _ = prepare(table, off)
    assert not np.allclose(
        unchanged[unchanged["experiment"] == 1][columns].groupby(
            unchanged["subject"]).mean().to_numpy(), 0, atol=1e-3)


def test_exclusion_rule():
    table = make_table()
    kept = drop_excluded(table, CONFIG)

    assert len(table) - len(kept) == 3               # three windows of s06_ex10
    assert not ((kept["subject"] == 6) & (kept["experiment"] == 10)).any()
