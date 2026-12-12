"""Tests for the ablation runner (M4)."""

import pytest

from src.ablation import apply_changes, run_ablations
from tests.test_evaluate import fake_config, fake_table


def test_apply_changes_changes_only_what_is_asked():
    config = {"window": {"length_s": 4.0, "overlap": 0.5}, "seed": 42}
    new = apply_changes(config, {"window": {"length_s": 2.0}})

    assert new == {"window": {"length_s": 2.0, "overlap": 0.5}, "seed": 42}
    assert config["window"]["length_s"] == 4.0  # the original is not touched


def test_misspelled_setting_is_rejected():
    with pytest.raises(KeyError):
        apply_changes({"window": {"length_s": 4.0}}, {"window": {"lenght_s": 2.0}})


def test_one_table_for_all_runs(tmp_path):
    plan = {
        "problems": ["a", "b"],
        "models": ["logreg"],
        "features": "all",
        "ablations": {
            "default": {},
            "k2": {"models": {"logreg": {"k": [2]}}},
        },
    }
    table = run_ablations(fake_table(), fake_config(tmp_path), plan)

    # 2 ablations x 2 problems x 1 model x 2 levels
    assert len(table) == 8
    assert set(table["ablation"]) == {"default", "k2"}
    assert set(table["level"]) == {"window", "recording"}
    assert (table["n_subjects"] == 6).all()
    assert {"accuracy_mean", "accuracy_sd", "f1_mean", "f1_sd"} <= set(table.columns)
    # every run also wrote its own files, tagged with the ablation name
    assert (tmp_path / "a__all__logreg__none__k2.csv").exists()
    