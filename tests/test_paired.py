"""Tests for the (b) vs (c) paired test (M3).

Example worked by hand, 5 subjects:

subject   b     c     diff (c-b)   |diff| rank
1        0.40  0.45     +0.05          3
2        0.35  0.33     -0.02          1
3        0.50  0.60     +0.10          5
4        0.30  0.38     +0.08          4
5        0.45  0.41     -0.04          2

T+ = 3 + 5 + 4 = 12, T- = 1 + 2 = 3 -> Wilcoxon statistic = min(T+, T-) = 3
Rank-biserial = (12 - 3) / (12 + 3) = 0.6
Mean difference = (0.05 - 0.02 + 0.10 + 0.08 - 0.04) / 5 = 0.034
Exact two-sided p: of the 2^5 = 32 sign patterns, 5 give T- <= 3
({}, {1}, {2}, {3}, {1,2}), so p = 2 * 5/32 = 0.3125
"""

import numpy as np
import pytest

from src.stats.paired import bootstrap_ci, holm, paired_test, rank_biserial

B = [0.40, 0.35, 0.50, 0.30, 0.45]
C = [0.45, 0.33, 0.60, 0.38, 0.41]


def test_hand_example():
    result = paired_test(B, C)
    assert result["statistic"] == 3
    assert result["p_value"] == pytest.approx(0.3125)
    assert result["rank_biserial"] == pytest.approx(0.6)
    assert result["mean_diff"] == pytest.approx(0.034)


def test_rank_biserial_all_same_direction():
    assert rank_biserial([0.1, 0.2, 0.3]) == pytest.approx(1.0)
    assert rank_biserial([-0.1, -0.2, -0.3]) == pytest.approx(-1.0)


def test_bootstrap_ci_contains_mean_and_is_reproducible():
    diff = np.array(C) - np.array(B)
    low, high = bootstrap_ci(diff)
    assert low < diff.mean() < high
    assert bootstrap_ci(diff) == bootstrap_ci(diff)


def test_holm():
    assert holm([0.01, 0.04, 0.03, 0.20]) == pytest.approx([0.04, 0.09, 0.09, 0.20])

    

def test_no_change_gives_p_one():
    result = paired_test([0.5, 0.6, 0.7], [0.5, 0.6, 0.7])
    assert result["p_value"] == 1.0
    assert result["rank_biserial"] == 0.0
    assert result["mean_diff"] == 0.0