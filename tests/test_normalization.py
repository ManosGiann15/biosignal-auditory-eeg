


from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import yaml

from src.preprocess.normalization import (
    METADATA_COLUMNS,
    compute_rest_statistics,
    normalise_features,
    rest_normalise,
)


ROOT = Path(__file__).resolve().parents[1]

FEATURE_COLUMNS = [
    "abspower__T7__alpha",
    "stats__F8__std",
]

FEATURE_A = FEATURE_COLUMNS[0]
FEATURE_B = FEATURE_COLUMNS[1]


@pytest.fixture
def feature_table():
    """Deterministic synthetic feature table for two subjects.

    Subject 1:
        Feature A rest mean = 10
        Feature A rest SD   = 2
        Feature B rest mean = 20
        Feature B rest SD   = 4

    Subject 2:
        Feature A rest mean = 30
        Feature A rest SD   = 6
        Feature B rest mean = 40
        Feature B rest SD   = 8
    """

    return pd.DataFrame(
        {
            "subject": [
                1, 1, 1, 1,
                2, 2, 2, 2,
            ],
            "experiment": [
                1, 2, 5, 6,
                1, 2, 5, 6,
            ],
            "condition": [
                "rest_open", "rest_closed", "native", "non_native",
                "rest_open", "rest_closed", "native", "non_native",
            ],
            "session": [
                1, 1, 0, 0,
                1, 1, 0, 0,
            ],
            "window": [
                0, 0, 0, 0,
                0, 0, 0, 0,
            ],
            FEATURE_A: [
                8.0, 12.0, 14.0, 6.0,
                24.0, 36.0, 42.0, 18.0,
            ],
            FEATURE_B: [
                16.0, 24.0, 28.0, 12.0,
                32.0, 48.0, 56.0, 24.0,
            ],
        }
    )


# ---------------------------------------------------------
# Mathematical correctness
# ---------------------------------------------------------


def test_known_rest_means(feature_table):
    means, _ = compute_rest_statistics(
        feature_table,
        FEATURE_COLUMNS,
    )

    np.testing.assert_allclose(
        means.loc[[1, 2]].to_numpy(),
        [
            [10.0, 20.0],
            [30.0, 40.0],
        ],
    )


def test_known_rest_standard_deviations(feature_table):
    _, standard_deviations = compute_rest_statistics(
        feature_table,
        FEATURE_COLUMNS,
    )

    np.testing.assert_allclose(
        standard_deviations.loc[[1, 2]].to_numpy(),
        [
            [2.0, 4.0],
            [6.0, 8.0],
        ],
    )


def test_known_normalised_values(feature_table):
    result = rest_normalise(
        feature_table,
        FEATURE_COLUMNS,
    )

    expected = [
        -1.0, 1.0, 2.0, -2.0,
        -1.0, 1.0, 2.0, -2.0,
    ]

    for column in FEATURE_COLUMNS:
        np.testing.assert_allclose(
            result[column].to_numpy(),
            expected,
        )


def test_normalised_rest_mean_is_zero(feature_table):
    result = rest_normalise(
        feature_table,
        FEATURE_COLUMNS,
    )

    means, _ = compute_rest_statistics(
        result,
        FEATURE_COLUMNS,
    )

    np.testing.assert_allclose(
        means.to_numpy(),
        0.0,
        atol=1e-12,
    )


def test_normalised_rest_sd_is_one(feature_table):
    result = rest_normalise(
        feature_table,
        FEATURE_COLUMNS,
    )

    _, standard_deviations = compute_rest_statistics(
        result,
        FEATURE_COLUMNS,
    )

    np.testing.assert_allclose(
        standard_deviations.to_numpy(),
        1.0,
        atol=1e-12,
    )


def test_custom_rest_experiment_selection(feature_table):
    means, standard_deviations = compute_rest_statistics(
        feature_table,
        FEATURE_COLUMNS,
        rest_experiments=[1],
    )

    assert means.loc[1, FEATURE_A] == pytest.approx(8.0)

    assert means.loc[2, FEATURE_A] == pytest.approx(24.0)

    np.testing.assert_allclose(
        standard_deviations.to_numpy(),
        0.0,
    )


def test_rest_windows_are_equally_weighted(feature_table):
    extended = pd.concat(
        [
            feature_table,
            feature_table.iloc[[0]],
        ],
        ignore_index=True,
    )

    means, standard_deviations = compute_rest_statistics(
        extended,
        FEATURE_COLUMNS,
    )

    expected = np.array([8.0, 12.0, 8.0])

    assert means.loc[1, FEATURE_A] == pytest.approx(
        expected.mean()
    )

    assert standard_deviations.loc[
        1, FEATURE_A
    ] == pytest.approx(
        expected.std(ddof=0)
    )


# ---------------------------------------------------------
# Mandatory independence tests
# ---------------------------------------------------------


def test_stimulation_does_not_change_rest_statistics(
    feature_table,
):
    original_means, original_sd = compute_rest_statistics(
        feature_table,
        FEATURE_COLUMNS,
    )

    modified = feature_table.copy(deep=True)

    stimulation_mask = ~modified["experiment"].isin(
        [1, 2]
    )

    modified.loc[
        stimulation_mask,
        FEATURE_COLUMNS,
    ] *= 1000.0

    modified_means, modified_sd = compute_rest_statistics(
        modified,
        FEATURE_COLUMNS,
    )

    pd.testing.assert_frame_equal(
        original_means,
        modified_means,
    )

    pd.testing.assert_frame_equal(
        original_sd,
        modified_sd,
    )


def test_other_subject_does_not_change_rest_statistics(
    feature_table,
):
    original_means, original_sd = compute_rest_statistics(
        feature_table,
        FEATURE_COLUMNS,
    )

    modified = feature_table.copy(deep=True)

    modified.loc[
        modified["subject"] == 2,
        FEATURE_COLUMNS,
    ] *= 1000.0

    modified_means, modified_sd = compute_rest_statistics(
        modified,
        FEATURE_COLUMNS,
    )

    pd.testing.assert_series_equal(
        original_means.loc[1],
        modified_means.loc[1],
    )

    pd.testing.assert_series_equal(
        original_sd.loc[1],
        modified_sd.loc[1],
    )

    assert not np.allclose(
        original_means.loc[2],
        modified_means.loc[2],
    )


def test_stimulation_does_not_change_normalised_rest(
    feature_table,
):
    original = rest_normalise(
        feature_table,
        FEATURE_COLUMNS,
    )

    modified = feature_table.copy(deep=True)

    rest_mask = modified["experiment"].isin([1, 2])

    modified.loc[
        ~rest_mask,
        FEATURE_COLUMNS,
    ] += 10000.0

    result = rest_normalise(
        modified,
        FEATURE_COLUMNS,
    )

    pd.testing.assert_frame_equal(
        original.loc[rest_mask],
        result.loc[rest_mask],
    )


def test_other_subject_does_not_change_normalised_values(
    feature_table,
):
    original = rest_normalise(
        feature_table,
        FEATURE_COLUMNS,
    )

    modified = feature_table.copy(deep=True)

    modified.loc[
        modified["subject"] == 2,
        FEATURE_COLUMNS,
    ] += 10000.0

    result = rest_normalise(
        modified,
        FEATURE_COLUMNS,
    )

    subject_one = modified["subject"] == 1

    pd.testing.assert_frame_equal(
        original.loc[subject_one],
        result.loc[subject_one],
    )


def test_condition_labels_do_not_change_statistics(
    feature_table,
):
    original_means, original_sd = compute_rest_statistics(
        feature_table,
        FEATURE_COLUMNS,
    )

    modified = feature_table.copy(deep=True)

    modified["condition"] = "arbitrary_label"

    modified_means, modified_sd = compute_rest_statistics(
        modified,
        FEATURE_COLUMNS,
    )

    pd.testing.assert_frame_equal(
        original_means,
        modified_means,
    )

    pd.testing.assert_frame_equal(
        original_sd,
        modified_sd,
    )


def test_features_are_independent(feature_table):
    original = rest_normalise(
        feature_table,
        FEATURE_COLUMNS,
    )

    modified = feature_table.copy(deep=True)

    modified[FEATURE_B] *= 1000.0

    result = rest_normalise(
        modified,
        FEATURE_COLUMNS,
    )

    pd.testing.assert_series_equal(
        original[FEATURE_A],
        result[FEATURE_A],
    )


# ---------------------------------------------------------
# Numerical robustness
# ---------------------------------------------------------


def test_zero_rest_sd_fallback(feature_table):
    table = feature_table.copy(deep=True)

    mask = (
        (table["subject"] == 1)
        & table["experiment"].isin([1, 2])
    )

    table.loc[mask, FEATURE_A] = 5.0

    means, standard_deviations = compute_rest_statistics(
        table,
        FEATURE_COLUMNS,
    )

    assert means.loc[1, FEATURE_A] == pytest.approx(5.0)

    assert standard_deviations.loc[
        1, FEATURE_A
    ] == pytest.approx(0.0)

    result = rest_normalise(
        table,
        FEATURE_COLUMNS,
    )

    np.testing.assert_allclose(
        result.loc[
            result["subject"] == 1,
            FEATURE_A,
        ].to_numpy(),
        [0.0, 0.0, 9.0, 1.0],
    )

    assert np.isfinite(
        result[FEATURE_COLUMNS].to_numpy()
    ).all()


def test_single_rest_window(feature_table):
    table = feature_table.loc[
        feature_table["experiment"] != 2
    ].copy()

    result = rest_normalise(
        table,
        FEATURE_COLUMNS,
    )

    assert np.isfinite(
        result[FEATURE_COLUMNS].to_numpy()
    ).all()

    np.testing.assert_allclose(
        result.loc[
            result["experiment"] == 1,
            FEATURE_COLUMNS,
        ].to_numpy(),
        0.0,
    )


def test_subject_without_rest_raises_error(feature_table):
    mask = ~(
        (feature_table["subject"] == 2)
        & feature_table["experiment"].isin([1, 2])
    )

    table = feature_table.loc[mask].copy()

    with pytest.raises(
        ValueError,
        match="Missing resting-state reference",
    ):
        rest_normalise(
            table,
            FEATURE_COLUMNS,
        )


def test_no_rest_recordings_raises_error(feature_table):
    table = feature_table.loc[
        ~feature_table["experiment"].isin([1, 2])
    ].copy()

    with pytest.raises(
        ValueError,
        match="No resting-state recordings",
    ):
        rest_normalise(
            table,
            FEATURE_COLUMNS,
        )


# ---------------------------------------------------------
# Interface and data preservation
# ---------------------------------------------------------


def test_output_shape_is_preserved(feature_table):
    result = rest_normalise(
        feature_table,
        FEATURE_COLUMNS,
    )

    assert result.shape == feature_table.shape


def test_metadata_is_preserved(feature_table):
    result = rest_normalise(
        feature_table,
        FEATURE_COLUMNS,
    )

    pd.testing.assert_frame_equal(
        feature_table[list(METADATA_COLUMNS)],
        result[list(METADATA_COLUMNS)],
    )


def test_original_table_is_not_modified(feature_table):
    original = feature_table.copy(deep=True)

    result = rest_normalise(
        feature_table,
        FEATURE_COLUMNS,
    )

    pd.testing.assert_frame_equal(
        feature_table,
        original,
    )

    assert result is not feature_table


def test_column_order_is_preserved(feature_table):
    result = rest_normalise(
        feature_table,
        list(reversed(FEATURE_COLUMNS)),
    )

    assert result.columns.tolist() == (
        feature_table.columns.tolist()
    )


def test_shuffled_rows_are_preserved(feature_table):
    shuffled = feature_table.sample(
        frac=1.0,
        random_state=42,
    )

    expected = rest_normalise(
        feature_table,
        FEATURE_COLUMNS,
    )

    result = rest_normalise(
        shuffled,
        FEATURE_COLUMNS,
    )

    pd.testing.assert_frame_equal(
        result,
        expected.loc[shuffled.index],
    )


@pytest.mark.parametrize(
    "index",
    [
        [100, 10, 300, 20, 500, 60, 700, 80],
        [10, 10, 20, 20, 30, 30, 40, 40],
    ],
)
def test_custom_index_is_preserved(feature_table, index):
    table = feature_table.copy(deep=True)

    table.index = index

    expected = rest_normalise(
        feature_table,
        FEATURE_COLUMNS,
    )

    result = rest_normalise(
        table,
        FEATURE_COLUMNS,
    )

    pd.testing.assert_index_equal(
        result.index,
        table.index,
    )

    np.testing.assert_allclose(
        result[FEATURE_COLUMNS].to_numpy(),
        expected[FEATURE_COLUMNS].to_numpy(),
    )


def test_feature_subset_is_supported(feature_table):
    result = rest_normalise(
        feature_table,
        [FEATURE_A],
    )

    pd.testing.assert_series_equal(
        feature_table[FEATURE_B],
        result[FEATURE_B],
    )

    assert not np.allclose(
        feature_table[FEATURE_A],
        result[FEATURE_A],
    )


def test_integer_features_produce_float_output(
    feature_table,
):
    table = feature_table.copy(deep=True)

    table[FEATURE_A] = table[FEATURE_A].astype(int)

    result = rest_normalise(
        table,
        [FEATURE_A],
    )

    assert pd.api.types.is_float_dtype(
        result[FEATURE_A].dtype
    )


# ---------------------------------------------------------
# Invalid input handling
# ---------------------------------------------------------


def test_invalid_table_type():
    with pytest.raises(TypeError):
        rest_normalise(
            [[1, 2], [3, 4]],
            FEATURE_COLUMNS,
        )


def test_empty_table(feature_table):
    with pytest.raises(
        ValueError,
        match="must not be empty",
    ):
        rest_normalise(
            feature_table.iloc[0:0],
            FEATURE_COLUMNS,
        )


@pytest.mark.parametrize(
    "column",
    METADATA_COLUMNS,
)
def test_missing_metadata_column(feature_table, column):
    table = feature_table.drop(columns=[column])

    with pytest.raises(
        ValueError,
        match="Missing metadata columns",
    ):
        rest_normalise(
            table,
            FEATURE_COLUMNS,
        )


def test_missing_metadata_value(feature_table):
    table = feature_table.copy(deep=True)

    table.loc[0, "subject"] = np.nan

    with pytest.raises(
        ValueError,
        match="Metadata columns",
    ):
        rest_normalise(
            table,
            FEATURE_COLUMNS,
        )


@pytest.mark.parametrize(
    "columns, message",
    [
        (["nonexistent_feature"], "Missing feature columns"),
        ([FEATURE_A, FEATURE_A], "duplicate"),
        ([], "At least one feature"),
        (FEATURE_A, "collection of column names"),
        (["subject", FEATURE_A], "Metadata columns cannot"),
    ],
)
def test_invalid_feature_selection(
    feature_table,
    columns,
    message,
):
    with pytest.raises(ValueError, match=message):
        rest_normalise(
            feature_table,
            columns,
        )


def test_duplicate_table_columns(feature_table):
    table = pd.concat(
        [
            feature_table,
            feature_table[[FEATURE_A]],
        ],
        axis=1,
    )

    with pytest.raises(
        ValueError,
        match="duplicate column names",
    ):
        rest_normalise(
            table,
            FEATURE_COLUMNS,
        )


@pytest.mark.parametrize(
    "invalid_value",
    [np.nan, np.inf, -np.inf],
)
def test_nonfinite_feature_values(
    feature_table,
    invalid_value,
):
    table = feature_table.copy(deep=True)

    table.loc[0, FEATURE_A] = invalid_value

    with pytest.raises(
        ValueError,
        match="NaN or infinite",
    ):
        rest_normalise(
            table,
            FEATURE_COLUMNS,
        )


@pytest.mark.parametrize(
    "invalid_value",
    ["invalid", True, 1.0 + 2.0j],
)
def test_invalid_feature_types(
    feature_table,
    invalid_value,
):
    table = feature_table.copy(deep=True)

    table[FEATURE_A] = invalid_value

    with pytest.raises(
        ValueError,
        match="real numerical",
    ):
        rest_normalise(
            table,
            FEATURE_COLUMNS,
        )


@pytest.mark.parametrize(
    "experiments, message",
    [
        ([], "At least one rest experiment"),
        ([1, 1], "duplicate identifiers"),
        ([1, None], "must not be missing"),
        ("12", "experiment identifiers"),
    ],
)
def test_invalid_rest_experiment_selection(
    feature_table,
    experiments,
    message,
):
    with pytest.raises(ValueError, match=message):
        rest_normalise(
            feature_table,
            FEATURE_COLUMNS,
            rest_experiments=experiments,
        )


def test_nonfinite_normalisation_output(feature_table):
    table = feature_table.copy(deep=True)

    mask = (
        (table["subject"] == 1)
        & table["experiment"].isin([1, 2])
    )

    table.loc[mask, FEATURE_A] = [-1e-100, 1e-100]

    table.loc[
        (table["subject"] == 1)
        & (table["experiment"] == 5),
        FEATURE_A,
    ] = 1e308

    with pytest.raises(
        ValueError,
        match="Normalisation produced",
    ):
        rest_normalise(
            table,
            FEATURE_COLUMNS,
        )


# ---------------------------------------------------------
# Configuration integration
# ---------------------------------------------------------


def test_normalisation_enabled(feature_table):
    config = {
        "features": {
            "rest_normalise": True,
            "rest_experiments": [1, 2],
        }
    }

    result = normalise_features(
        feature_table,
        FEATURE_COLUMNS,
        config,
    )

    expected = rest_normalise(
        feature_table,
        FEATURE_COLUMNS,
    )

    pd.testing.assert_frame_equal(
        result,
        expected,
    )


def test_normalisation_disabled(feature_table):
    config = {
        "features": {
            "rest_normalise": False,
            "rest_experiments": [1, 2],
        }
    }

    result = normalise_features(
        feature_table,
        FEATURE_COLUMNS,
        config,
    )

    pd.testing.assert_frame_equal(
        result,
        feature_table,
    )

    assert result is not feature_table


def test_disabled_normalisation_does_not_require_rest(
    feature_table,
):
    table = feature_table.loc[
        ~feature_table["experiment"].isin([1, 2])
    ].copy()

    config = {
        "features": {
            "rest_normalise": False,
            "rest_experiments": [1, 2],
        }
    }

    result = normalise_features(
        table,
        FEATURE_COLUMNS,
        config,
    )

    pd.testing.assert_frame_equal(
        table,
        result,
    )


def test_configured_rest_experiments(feature_table):
    config = {
        "features": {
            "rest_normalise": True,
            "rest_experiments": [1],
        }
    }

    result = normalise_features(
        feature_table,
        FEATURE_COLUMNS,
        config,
    )

    expected = rest_normalise(
        feature_table,
        FEATURE_COLUMNS,
        rest_experiments=[1],
    )

    pd.testing.assert_frame_equal(
        result,
        expected,
    )


@pytest.mark.parametrize(
    "invalid_switch",
    ["true", "false", 1, 0, None],
)
def test_invalid_configuration_switch(
    feature_table,
    invalid_switch,
):
    config = {
        "features": {
            "rest_normalise": invalid_switch,
            "rest_experiments": [1, 2],
        }
    }

    with pytest.raises(
        ValueError,
        match="must be a Boolean",
    ):
        normalise_features(
            feature_table,
            FEATURE_COLUMNS,
            config,
        )


def test_default_project_configuration(feature_table):
    config_path = ROOT / "configs" / "default.yaml"

    with config_path.open() as file:
        config = yaml.safe_load(file)

    assert config["features"]["rest_normalise"] is True

    assert config["features"]["rest_experiments"] == [1, 2]

    result = normalise_features(
        feature_table,
        FEATURE_COLUMNS,
        config,
    )

    expected = rest_normalise(
        feature_table,
        FEATURE_COLUMNS,
    )

    pd.testing.assert_frame_equal(
        result,
        expected,
    )
