"""Tests for the window ablation table and figure (M5)."""

import matplotlib

matplotlib.use("Agg")

import pandas as pd

from scripts.window_ablation import window_figure, window_settings, window_table

CONFIG = {"window": {"length_s": 4.0, "overlap": 0.5}, "seed": 42}
PLAN = {
    "ablations": {
        "default": {},
        "w2_o0": {"window": {"length_s": 2.0, "overlap": 0.0}},
        "w8_o50": {"window": {"length_s": 8.0, "overlap": 0.5}},
        "norest": {"features": {"rest_normalise": False}},
    }
}


def fake_comparison():
    """Two problems, one model, both levels; accuracy grows with window length."""
    rows = []
    for name, accuracy in [("default", 0.6), ("w2_o0", 0.5), ("w8_o50", 0.7), ("norest", 0.1)]:
        for problem in ["a", "b"]:
            for level in ["window", "recording"]:
                rows.append({"ablation": name, "problem": problem, "model": "logreg",
                             "level": level, "accuracy_mean": accuracy, "accuracy_sd": 0.1})
    return pd.DataFrame(rows)


def test_only_window_ablations_are_kept():
    settings = window_settings(PLAN, CONFIG)
    assert settings == {"default": (4.0, 0.5), "w2_o0": (2.0, 0.0), "w8_o50": (8.0, 0.5)}


def test_table_has_one_row_per_window_setting():
    table = window_table(fake_comparison(), window_settings(PLAN, CONFIG))
    assert list(table.index) == [(2.0, 0.0), (4.0, 0.5), (8.0, 0.5)]
    assert table.loc[(8.0, 0.5), ("a", "logreg")] == "0.700 ± 0.100"
    assert "norest" not in str(table)  # 0.100 accuracy of norest never appears


def test_figure_has_one_panel_per_problem():
    fig = window_figure(fake_comparison(), window_settings(PLAN, CONFIG))
    assert len(fig.axes) == 2