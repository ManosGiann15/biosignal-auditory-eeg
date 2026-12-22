"""Tests for the full permutation run (task E7), on small random data."""

import copy

import numpy as np
import pandas as pd
import pytest

from scripts import run_e7
from src.evaluate.cv import permutation_test
from src.evaluate.experiment import run_experiment
from src.models.pipeline import build
from src.stats.paired import holm
from tests.test_evaluate import fake_config, fake_table

RUN = "b__all__lda__none"


def setup(folder, n=6, problems=("b",), models=("lda",)):
    """Stub data with its real results already in summary.csv, as after E5."""
    config = fake_config(folder)
    config["permutation"] = {"n": n}
    table = fake_table()
    for problem in problems:
        for model in models:
            run_experiment(table, problem, "all", model, config)
    return table, config


def scores(config, run=RUN):
    """Saved scores without the runtimes, which differ every time."""
    return pd.read_csv(run_e7.permutation_path(config, run)).drop(columns="seconds")


def test_stopped_and_resumed_run_equals_an_uninterrupted_one(tmp_path, monkeypatch):
    table, config = setup(tmp_path / "whole")
    run_e7.run_all(table, config, ["b"], ["lda"], 6, 1)

    table, stopped = setup(tmp_path / "stopped")
    save = run_e7.save_scores

    def save_then_stop(rows, path):
        save(rows, path)
        if len(rows) == 4:  # the real labels and 3 shuffles
            raise KeyboardInterrupt

    monkeypatch.setattr(run_e7, "save_scores", save_then_stop)
    with pytest.raises(KeyboardInterrupt):
        run_e7.run_all(table, stopped, ["b"], ["lda"], 6, 1)
    assert len(scores(stopped)) == 4
    assert not (tmp_path / "stopped" / "e7_pvalues.csv").exists()

    monkeypatch.setattr(run_e7, "save_scores", save)
    run_e7.run_all(table, stopped, ["b"], ["lda"], 6, 1)

    pd.testing.assert_frame_equal(scores(stopped), scores(config))


def test_number_of_jobs_does_not_matter(tmp_path):
    table, one = setup(tmp_path / "one")
    run_e7.run_all(table, one, ["b"], ["lda"], 6, 1)
    table, two = setup(tmp_path / "two")
    run_e7.run_all(table, two, ["b"], ["lda"], 6, 2)

    pd.testing.assert_frame_equal(scores(one), scores(two))


def test_same_p_values_as_permutation_test(tmp_path):
    table, config = setup(tmp_path)
    run_e7.run_all(table, config, ["b"], ["lda"], 6, 1)
    X, y, ids = run_e7.prepare(table, "b", config)
    expected, null = permutation_test(X, y, ids, *build("lda", config), config["cv"], 6)

    got = pd.read_csv(tmp_path / "e7_pvalues.csv").set_index("level")
    for level in ("window", "recording"):
        assert got.loc[level, "p_value"] == expected.loc[level, "p_value"]
        assert np.allclose(scores(config)[level][1:], null[level], atol=1e-12)


def test_summary_changes_only_in_the_two_columns_of_that_run(tmp_path):
    table, config = setup(tmp_path, models=("lda", "knn"))
    path = tmp_path / "summary.csv"
    before = path.read_bytes()
    old = pd.read_csv(path, dtype=str, keep_default_na=False)

    run_e7.run_all(table, config, ["b"], ["lda"], 3, 1)
    assert path.read_bytes() == before  # not all shuffles done: no p-value

    run_e7.run_all(table, config, ["b"], ["lda"], 6, 1)
    new = pd.read_csv(path, dtype=str, keep_default_na=False)
    filled = ["p_value", "n_permutations"]
    pd.testing.assert_frame_equal(new.drop(columns=filled), old.drop(columns=filled))
    assert (new.loc[new["run"] == RUN, filled] != "").all(axis=None)
    assert (new.loc[new["run"] != RUN, filled] == "").all(axis=None)
    assert [f.read_bytes() for f in (tmp_path / "backups").iterdir()] == [before]


def test_stops_if_real_score_or_settings_changed(tmp_path):
    table, config = setup(tmp_path)
    run_e7.run_all(table, config, ["b"], ["lda"], 2, 1)
    other = copy.deepcopy(config)
    other["models"]["lda"]["shrinkage"] = [0.5]
    with pytest.raises(SystemExit, match="other data or settings"):
        run_e7.run_all(table, other, ["b"], ["lda"], 3, 1)

    summary = pd.read_csv(tmp_path / "summary.csv")
    summary["accuracy_mean"] += 0.01
    summary.to_csv(tmp_path / "summary.csv", index=False)
    with pytest.raises(SystemExit, match="in summary.csv"):
        run_e7.run_all(table, config, ["b"], ["lda"], 3, 1)
    with pytest.raises(SystemExit, match="not in summary.csv yet"):
        run_e7.run_all(table, config, ["c"], ["lda"], 3, 1)


def test_holm_waits_until_the_whole_group_is_finished(tmp_path):
    config = fake_config(tmp_path)
    config["permutation"] = {"n": 9}
    rng = np.random.default_rng(0)
    runs = [run_e7.run_name(p, m, config) for p in run_e7.PROBLEMS for m in run_e7.MODELS]
    chance = {run: 0.5 for run in runs}

    def fake_scores(run):
        run_e7.save_scores([{"shuffle": i, "window": s, "recording": s, "seconds": 1.0}
                            for i, s in enumerate(rng.random(10))],
                           run_e7.permutation_path(config, run))

    for run in runs[1:]:  # all but one of (a), (b), (c); all of drift
        fake_scores(run)
    table = run_e7.collect(config, chance)
    window = table[table["level"] == "window"].set_index("run")
    assert window.loc[runs[1:15], "p_holm"].isna().all()
    assert np.allclose(window.loc[runs[15:], "p_holm"], holm(window.loc[runs[15:], "p_value"]))

    fake_scores(runs[0])
    table = run_e7.collect(config, chance)
    window = table[table["level"] == "window"].set_index("run")
    assert np.allclose(window.loc[runs[:15], "p_holm"], holm(window.loc[runs[:15], "p_value"]))
    recording = table[table["level"] == "recording"]
    assert recording["p_holm"].isna().all() and (recording["correction"] == "uncorrected").all()
