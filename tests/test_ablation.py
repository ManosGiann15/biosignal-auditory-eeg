"""Tests for the ablation runner (M4)."""

import pandas as pd
import pytest

from src.ablation import apply_changes, load_or_build, run_ablations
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
    table = run_ablations(fake_config(tmp_path), plan, load_table=lambda settings: fake_table())

    # 2 ablations x 2 problems x 1 model x 2 levels
    assert len(table) == 8
    assert set(table["ablation"]) == {"default", "k2"}
    assert set(table["level"]) == {"window", "recording"}
    assert (table["n_subjects"] == 6).all()
    assert {"accuracy_mean", "accuracy_sd", "f1_mean", "f1_sd"} <= set(table.columns)
    # every run also wrote its own files, tagged with the ablation name
    assert (tmp_path / "a__all__logreg__none__k2.csv").exists()


def test_each_ablation_gets_its_own_feature_table(tmp_path):
    seen = []

    def load_table(settings):
        seen.append(settings["window"]["length_s"])
        return fake_table()

    config = fake_config(tmp_path)
    config["window"] = {"length_s": 4.0, "overlap": 0.5}
    plan = {
        "problems": ["a"],
        "models": ["logreg"],
        "features": "all",
        "ablations": {
            "default": {},
            "w2_o0": {"window": {"length_s": 2.0, "overlap": 0.0}},
        },
    }
    run_ablations(config, plan, load_table)

    assert seen == [4.0, 2.0]  # the 2 s ablation asked for the 2 s table


def test_existing_table_is_loaded_not_rebuilt(tmp_path, monkeypatch):
    pytest.importorskip("pyarrow")
    config = {
        "paths": {"processed": str(tmp_path)},
        "window": {"length_s": 2.0, "overlap": 0.0},
        "preprocess": {"emd": {"enabled": False}},
    }
    table = fake_table()
    table.to_parquet(tmp_path / "features_w2_o0_emdoff.parquet", index=False)

    def must_not_build(settings):
        raise AssertionError("the table exists, it should not be built again")

    monkeypatch.setattr("src.ablation.build_features", must_not_build)
    pd.testing.assert_frame_equal(load_or_build(config), table)

def test_resume_skips_finished_runs_and_gives_the_same_table(tmp_path):
    plan = {
        "problems": ["a", "b"],
        "models": ["logreg"],
        "features": "all",
        "ablations": {"default": {}, "k2": {"models": {"logreg": {"k": [2]}}}},
    }
    config = fake_config(tmp_path)
    first = run_ablations(config, plan, load_table=lambda settings: fake_table())

    # pretend the run stopped before (b, k2): remove that run's score file
    (tmp_path / "b__all__logreg__none__k2.csv").unlink()
    loads = []

    def load_table(settings):
        loads.append(1)
        return fake_table()

    second = run_ablations(config, plan, load_table=load_table, resume=True)

    assert loads == [1]  # only the ablation with a missing run loads its table
    assert (tmp_path / "b__all__logreg__none__k2.csv").exists()  # missing run redone
    pd.testing.assert_frame_equal(first, second)