
"""Tests for the D8 pipeline entry point."""

from copy import deepcopy

import pandas as pd
import pytest

import run


@pytest.fixture
def config(tmp_path):
    return {
        "paths": {
            "raw": str(tmp_path / "raw"),
            "parquet": str(tmp_path / "parquet"),
            "processed": str(tmp_path / "processed"),
            "results": str(tmp_path / "results"),
        },
        "run": {
            "problems": ["a", "b", "c"],
            "features": "all",
        },
        "models": {
            "logreg": {},
            "lda": {},
            "svm": {},
            "rf": {},
            "knn": {},
        },
    }


@pytest.fixture
def mocked_pipeline(monkeypatch):
    calls = []
    table = pd.DataFrame({"feature": [1.0, 2.0]})

    def download(raw_dir, parquet_dir):
        calls.append("download")

    def build(settings):
        calls.append("features")
        return table

    def evaluate(data, settings, problems, models, features):

        assert data is table
        assert problems == ["a", "b", "c"]
        assert models == ["logreg", "lda", "svm", "rf", "knn"]
        assert features == "all"

        calls.append("evaluation")
        return ["example_run"]

    monkeypatch.setattr(run, "download_dataset", download)
    monkeypatch.setattr(run, "build_features", build)
    monkeypatch.setattr(run, "run_all", evaluate)

    return calls


def test_pipeline_execution_order(config, mocked_pipeline):
    completed = run.run_pipeline(config)

    assert mocked_pipeline == [
        "download",
        "features",
        "evaluation",
    ]

    assert completed == ["example_run"]


def test_pipeline_skips_download(config, mocked_pipeline):
    run.run_pipeline(config, skip_download=True)

    assert mocked_pipeline == [
        "features",
        "evaluation",
    ]


def test_pipeline_preserves_config(config, mocked_pipeline):
    original = deepcopy(config)

    run.run_pipeline(config)

    assert config == original


def test_pipeline_rejects_existing_results(config, mocked_pipeline):
    from pathlib import Path

    results = Path(config["paths"]["results"])
    results.mkdir(parents=True)
    (results / "summary.csv").write_text(
        "run\nold_run\n",
        encoding="utf-8",
    )

    with pytest.raises(FileExistsError):
        run.run_pipeline(config)

    assert mocked_pipeline == []


def test_pipeline_stops_if_feature_generation_fails(
    config, mocked_pipeline, monkeypatch
):
    def fail(settings):
        raise ValueError("Invalid feature table")

    monkeypatch.setattr(run, "build_features", fail)

    with pytest.raises(ValueError, match="Invalid feature table"):
        run.run_pipeline(config)

    assert mocked_pipeline == ["download"]


@pytest.mark.parametrize("problems", [[], ["unknown"]])
def test_pipeline_rejects_invalid_problems(
    config, mocked_pipeline, problems
):
    config["run"]["problems"] = problems

    with pytest.raises(ValueError):
        run.run_pipeline(config)

    assert mocked_pipeline == []


def test_pipeline_rejects_empty_models(config, mocked_pipeline):
    config["models"] = {}

    with pytest.raises(ValueError):
        run.run_pipeline(config)

    assert mocked_pipeline == []


def test_pipeline_rejects_invalid_features(
    config, mocked_pipeline
):
    config["run"]["features"] = "unknown"

    with pytest.raises(ValueError):
        run.run_pipeline(config)

    assert mocked_pipeline == []
