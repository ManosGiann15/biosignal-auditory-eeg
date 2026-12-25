"""Regression tests for the D8 fixed-parameter baseline pipeline."""

from copy import deepcopy
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pandas as pd
import pytest
import yaml

from sklearn.model_selection import GridSearchCV
from sklearn.pipeline import Pipeline

import run

from src.evaluate.baseline import predict_fixed
from src.evaluate.experiment import run_experiment
from src.models.pipeline import build


MODELS = ["logreg", "lda", "svm", "rf", "knn"]


@pytest.fixture
def config(tmp_path):
    settings = yaml.safe_load(
        Path("configs/default.yaml").read_text(
            encoding="utf-8"
        )
    )

    settings["paths"]["results"] = str(tmp_path)
    settings["cv"]["n_jobs"] = 1

    return settings


@pytest.fixture
def synthetic_data():
    rng = np.random.default_rng(42)

    groups = np.repeat(np.arange(1, 7), 12)
    y = np.tile(np.arange(12) % 3, 6)

    X = rng.normal(size=(len(y), 20))

    for label in range(3):
        X[y == label, label] += 5.0

    order = rng.permutation(len(y))

    return X[order], y[order], groups[order]


@pytest.fixture
def feature_table():
    rng = np.random.default_rng(42)

    recordings = [
        (experiment, session)
        for experiment in (1, 2)
        for session in (1, 2, 3)
    ]

    recordings += [
        (experiment, 0)
        for experiment in range(5, 11)
    ]

    table = pd.DataFrame(
        [
            (subject, experiment, "synthetic", session, window)
            for subject in range(1, 7)
            for experiment, session in recordings
            for window in range(4)
        ],
        columns=[
            "subject",
            "experiment",
            "condition",
            "session",
            "window",
        ],
    )

    for channel in ("T7", "F8", "Cz", "P4"):
        for band in ("delta", "theta", "alpha", "beta", "gamma"):
            name = f"abspower__{channel}__{band}"
            table[name] = rng.normal(size=len(table))

    return table


def test_baseline_configuration(config):
    assert set(config["baseline"]) == set(MODELS)

    for model in MODELS:
        pipeline, grid = build(model, config)
        parameters = config["baseline"][model]

        assert parameters
        assert parameters["select__k"] == "all"
        assert set(parameters) <= set(pipeline.get_params())
        assert grid

        pipeline.set_params(**parameters)


@pytest.mark.parametrize("model", MODELS)
def test_fixed_classifier_without_grid_search(
    config, synthetic_data, model
):
    X, y, groups = synthetic_data

    pipeline, _ = build(model, config)
    pipeline.set_params(**config["baseline"][model])

    with patch.object(
        GridSearchCV,
        "fit",
        side_effect=AssertionError("Unexpected grid search"),
    ):
        result = predict_fixed(X, y, groups, pipeline)

    assert len(result) == len(y)

    np.testing.assert_array_equal(
        result["subject"].to_numpy(), groups
    )

    np.testing.assert_array_equal(
        result["y_true"].to_numpy(), y
    )

    probabilities = result[
        ["score_0", "score_1", "score_2"]
    ].to_numpy()

    assert np.isfinite(probabilities).all()
    assert (probabilities >= 0).all()
    assert (probabilities <= 1).all()

    np.testing.assert_allclose(
        probabilities.sum(axis=1),
        1.0,
        atol=1e-8,
    )

    assert not hasattr(
        pipeline.named_steps["scale"], "mean_"
    )


def test_subject_isolation(config, synthetic_data):
    X, y, groups = synthetic_data

    pipeline, _ = build("logreg", config)
    pipeline.set_params(**config["baseline"]["logreg"])

    training_sets = []
    original_fit = Pipeline.fit

    def trace_fit(self, inputs, labels, *args, **kwargs):
        training_sets.append(np.asarray(inputs).copy())

        return original_fit(
            self, inputs, labels, *args, **kwargs
        )

    with patch.object(Pipeline, "fit", trace_fit):
        predict_fixed(X, y, groups, pipeline)

    assert len(training_sets) == len(np.unique(groups))

    for subject, training in zip(
        np.unique(groups), training_sets
    ):
        np.testing.assert_array_equal(
            training,
            X[groups != subject],
        )


def test_binary_classification(config, synthetic_data):
    X, y, groups = synthetic_data

    y = y % 2

    pipeline, _ = build("logreg", config)
    pipeline.set_params(**config["baseline"]["logreg"])

    result = predict_fixed(X, y, groups, pipeline)

    assert "score_0" in result
    assert "score_1" in result
    assert "score_2" not in result


def test_rejects_single_subject(config, synthetic_data):
    X, y, groups = synthetic_data
    pipeline, _ = build("logreg", config)

    with pytest.raises(ValueError):
        predict_fixed(
            X, y, np.ones_like(groups), pipeline
        )


def test_rejects_single_class(config, synthetic_data):
    X, y, groups = synthetic_data
    pipeline, _ = build("logreg", config)

    with pytest.raises(ValueError):
        predict_fixed(
            X, np.zeros_like(y), groups, pipeline
        )


def test_rejects_mismatched_lengths(config, synthetic_data):
    X, y, groups = synthetic_data
    pipeline, _ = build("logreg", config)

    with pytest.raises(ValueError):
        predict_fixed(X[:-1], y, groups, pipeline)


def test_missing_baseline_configuration(
    config, feature_table
):
    del config["baseline"]["svm"]

    with pytest.raises(ValueError):
        run.run_all(
            feature_table,
            config,
            ["a"],
            MODELS,
        )


def test_empty_fixed_parameters(config, feature_table):
    with pytest.raises(ValueError):
        run_experiment(
            feature_table,
            "a",
            "all",
            "logreg",
            config,
            fixed_params={},
        )


def test_existing_optimisation_path(config, feature_table):
    with patch(
        "src.evaluate.experiment.run_nested_cv",
        side_effect=RuntimeError("Nested CV reached"),
    ) as nested:

        with pytest.raises(
            RuntimeError, match="Nested CV reached"
        ):
            run_experiment(
                feature_table,
                "a",
                "all",
                "logreg",
                config,
            )

    nested.assert_called_once()


def test_baseline_result_files(
    config, feature_table, tmp_path
):
    predictions, scores = run_experiment(
        feature_table,
        "a",
        "all",
        "logreg",
        config,
        fixed_params=config["baseline"]["logreg"],
    )

    name = "a__all__logreg__rest__baseline"

    assert (tmp_path / "summary.csv").exists()
    assert (tmp_path / f"{name}.csv").exists()

    assert (
        tmp_path / "predictions" / f"{name}.csv"
    ).exists()

    summary = pd.read_csv(tmp_path / "summary.csv")

    assert set(summary["run"]) == {name}
    assert set(summary["tag"]) == {"baseline"}

    assert set(scores["level"]) == {
        "window", "recording"
    }

    assert len(summary) == 2

    excluded = (
        (predictions["subject"] == 6)
        & (predictions["experiment"] == 10)
        & (predictions["session"] == 0)
    )

    assert not excluded.any()


def test_baseline_cli_result_isolation(
    config, tmp_path, monkeypatch
):
    monkeypatch.setattr(
        run, "load_config", lambda path: deepcopy(config)
    )

    monkeypatch.setattr("sys.argv", ["run.py"])

    with patch.object(run, "run_pipeline") as runner:
        run.main()

    settings = runner.call_args.args[0]

    assert Path(settings["paths"]["results"]) == (
        tmp_path / "baseline"
    )


def test_complete_baseline_pipeline(
    config, feature_table, tmp_path, monkeypatch
):
    original = deepcopy(config)

    monkeypatch.setattr(
        run,
        "build_features",
        lambda settings: feature_table.copy(),
    )

    with patch.object(
        GridSearchCV,
        "fit",
        side_effect=AssertionError("Unexpected grid search"),
    ):
        completed = run.run_pipeline(
            config,
            skip_download=True,
        )

    assert config == original
    assert len(completed) == 15
    assert len(set(completed)) == 15

    expected = {
        f"{problem}__all__{model}__rest__baseline"
        for problem in ("a", "b", "c")
        for model in MODELS
    }

    assert set(completed) == expected

    summary = pd.read_csv(tmp_path / "summary.csv")

    assert len(summary) == 30
    assert set(summary["run"]) == expected

    assert set(summary["level"]) == {
        "window", "recording"
    }

    assert set(summary["model"]) == set(MODELS)
    assert set(summary["tag"]) == {"baseline"}
    assert set(summary["norm"]) == {"rest"}

    for name in completed:

        prediction_path = (
            tmp_path / "predictions" / f"{name}.csv"
        )

        assert prediction_path.exists()
        assert (tmp_path / f"{name}.csv").exists()

        predictions = pd.read_csv(prediction_path)

        assert not predictions.empty

        probabilities = predictions.filter(
            regex="^score_"
        ).to_numpy()

        assert np.isfinite(probabilities).all()

        np.testing.assert_allclose(
            probabilities.sum(axis=1),
            1.0,
            atol=1e-8,
        )

        if name.startswith("c__"):
            assert 6 not in set(predictions["subject"])
