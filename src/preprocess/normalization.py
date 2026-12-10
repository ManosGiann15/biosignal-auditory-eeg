
"""Per-subject resting-state EEG feature normalisation.

D6 implements feature-level z-score normalisation using
each participant's own resting EEG recordings.

No auditory stimulation observations or classification
labels are used to estimate the reference statistics.
"""

import numpy as np
import pandas as pd


METADATA_COLUMNS = (
    "subject",
    "experiment",
    "condition",
    "session",
    "window",
)

DEFAULT_REST_EXPERIMENTS = (1, 2)


def _validate_inputs(
    table,
    feature_columns,
    rest_experiments,
):
    """Validate the feature table and reference settings."""

    if not isinstance(table, pd.DataFrame):
        raise TypeError("table must be a pandas DataFrame.")

    if table.empty:
        raise ValueError("The feature table must not be empty.")

    if not table.columns.is_unique:
        raise ValueError(
            "The feature table contains duplicate column names."
        )

    missing_metadata = [
        column
        for column in METADATA_COLUMNS
        if column not in table.columns
    ]

    if missing_metadata:
        raise ValueError(
            f"Missing metadata columns: {missing_metadata}"
        )

    if table[list(METADATA_COLUMNS)].isna().any().any():
        raise ValueError(
            "Metadata columns must not contain missing values."
        )

    if isinstance(feature_columns, (str, bytes)):
        raise ValueError(
            "feature_columns must be a collection of column names."
        )

    feature_columns = list(feature_columns)

    if not feature_columns:
        raise ValueError(
            "At least one feature column must be selected."
        )

    if len(feature_columns) != len(set(feature_columns)):
        raise ValueError(
            "feature_columns contains duplicate column names."
        )

    metadata_features = [
        column
        for column in feature_columns
        if column in METADATA_COLUMNS
    ]

    if metadata_features:
        raise ValueError(
            "Metadata columns cannot be normalised: "
            f"{metadata_features}"
        )

    missing_features = [
        column
        for column in feature_columns
        if column not in table.columns
    ]

    if missing_features:
        raise ValueError(
            f"Missing feature columns: {missing_features}"
        )

    for column in feature_columns:
        dtype = table[column].dtype

        if (
            not pd.api.types.is_numeric_dtype(dtype)
            or pd.api.types.is_bool_dtype(dtype)
            or pd.api.types.is_complex_dtype(dtype)
        ):
            raise ValueError(
                f"Feature '{column}' must contain "
                "real numerical values."
            )

    values = table[feature_columns].to_numpy(
        dtype=np.float64,
        na_value=np.nan,
    )

    if not np.isfinite(values).all():
        raise ValueError(
            "Selected features contain NaN or infinite values."
        )

    if rest_experiments is None:
        rest_experiments = DEFAULT_REST_EXPERIMENTS

    if isinstance(rest_experiments, (str, bytes)):
        raise ValueError(
            "rest_experiments must contain experiment identifiers."
        )

    rest_experiments = list(rest_experiments)

    if not rest_experiments:
        raise ValueError(
            "At least one rest experiment must be selected."
        )

    if any(pd.isna(value) for value in rest_experiments):
        raise ValueError(
            "Rest experiment identifiers must not be missing."
        )

    if len(rest_experiments) != len(set(rest_experiments)):
        raise ValueError(
            "rest_experiments contains duplicate identifiers."
        )

    return feature_columns, rest_experiments


def compute_rest_statistics(
    table,
    feature_columns,
    rest_experiments=None,
):
    """Calculate subject-specific resting feature statistics.

    Parameters
    ----------
    table : pandas.DataFrame
        Feature table containing B3 metadata and features.

    feature_columns : iterable of str
        Numerical features to be normalised.

    rest_experiments : iterable, optional
        Resting reference experiment identifiers.
        Defaults to experiments 1 and 2.

    Returns
    -------
    means : pandas.DataFrame
        Resting feature means indexed by subject.

    standard_deviations : pandas.DataFrame
        Resting population standard deviations indexed
        by subject.

    Notes
    -----
    Only resting observations from the same participant
    contribute to that participant's reference statistics.

    Zero standard deviations are retained in the returned
    statistics. Numerical protection is applied separately
    during the transformation.
    """

    feature_columns, rest_experiments = _validate_inputs(
        table,
        feature_columns,
        rest_experiments,
    )

    # Identify resting observations.
    rest_mask = table["experiment"].isin(rest_experiments)

    if not rest_mask.any():
        raise ValueError(
            "No resting-state recordings were found."
        )

    # Select only subject identifiers and resting features.
    rest = table.loc[
        rest_mask,
        ["subject", *feature_columns],
    ].copy()

    rest[feature_columns] = rest[feature_columns].astype(
        np.float64
    )

    # Calculate independent statistics for every subject.
    grouped = rest.groupby(
        "subject",
        sort=False,
        observed=True,
    )[feature_columns]

    means = grouped.mean()

    standard_deviations = grouped.std(ddof=0)

    # Every participant must have a resting reference.
    all_subjects = pd.Index(
        table["subject"].unique(),
        name="subject",
    )

    missing_subjects = all_subjects[
        ~all_subjects.isin(means.index)
    ]

    if len(missing_subjects) > 0:
        raise ValueError(
            "Missing resting-state reference for subjects: "
            f"{missing_subjects.tolist()}"
        )

    if not np.isfinite(
        means.to_numpy(dtype=np.float64)
    ).all():
        raise ValueError(
            "Non-finite resting means were calculated."
        )

    if not np.isfinite(
        standard_deviations.to_numpy(dtype=np.float64)
    ).all():
        raise ValueError(
            "Non-finite resting standard deviations were calculated."
        )

    return means, standard_deviations


def rest_normalise(
    table,
    feature_columns,
    rest_experiments=None,
):
    """Normalise features relative to each subject's rest EEG.

    Implements the feature normalisation interface
    specified in B3 of docs/INTERFACES.md.

    For every subject and feature:

        z = (x - rest_mean) / rest_sd

    Exactly zero resting standard deviations are replaced
    with a denominator of 1.0 to avoid division by zero.

    Parameters
    ----------
    table : pandas.DataFrame
        Original feature table.

    feature_columns : iterable of str
        Features to be normalised.

    rest_experiments : iterable, optional
        Reference experiment identifiers.
        Defaults to experiments 1 and 2.

    Returns
    -------
    pandas.DataFrame
        Normalised feature table preserving the input
        shape, metadata, index, row order and column order.

    Notes
    -----
    The original DataFrame is never modified.

    Use of resting data from a held-out participant assumes
    that separate participant-specific calibration is
    available under the evaluation protocol.
    """

    if isinstance(feature_columns, (str, bytes)):
        raise ValueError(
            "feature_columns must be a collection of column names."
        )

    feature_columns = list(feature_columns)

    means, standard_deviations = compute_rest_statistics(
        table,
        feature_columns,
        rest_experiments,
    )

    # Avoid division by zero for constant resting features.
    safe_standard_deviations = standard_deviations.mask(
        standard_deviations == 0.0,
        1.0,
    )

    # Match each row with its own participant's statistics.
    subjects = table["subject"].to_numpy()

    row_means = means.reindex(subjects).to_numpy(
        dtype=np.float64
    )

    row_standard_deviations = (
        safe_standard_deviations
        .reindex(subjects)
        .to_numpy(dtype=np.float64)
    )

    values = table[feature_columns].to_numpy(
        dtype=np.float64
    )

    # Apply subject-specific resting z-scores.
    with np.errstate(
        divide="ignore",
        invalid="ignore",
        over="ignore",
    ):
        normalised_values = (
            values - row_means
        ) / row_standard_deviations

    if not np.isfinite(normalised_values).all():
        raise ValueError(
            "Normalisation produced NaN or infinite values."
        )

    # Preserve the input table and all metadata.
    normalised = table.copy(deep=True)

    # Positional assignment preserves arbitrary row indices.
    for position, column in enumerate(feature_columns):
        normalised[column] = normalised_values[:, position]

    return normalised


def normalise_features(
    table,
    feature_columns,
    config,
):
    """Apply configurable resting-state normalisation.

    Configuration keys
    ------------------
    features.rest_normalise : bool
        Enables or disables normalisation.

    features.rest_experiments : list
        Experiment identifiers used as resting reference.

    Returns
    -------
    pandas.DataFrame
        Normalised features when enabled, otherwise
        an independent copy of the original table.
    """

    feature_config = config["features"]

    enabled = feature_config["rest_normalise"]

    if not isinstance(enabled, bool):
        raise ValueError(
            "features.rest_normalise must be a Boolean."
        )

    if not isinstance(table, pd.DataFrame):
        raise TypeError(
            "table must be a pandas DataFrame."
        )

    if not enabled:
        return table.copy(deep=True)

    rest_experiments = feature_config.get(
        "rest_experiments",
        DEFAULT_REST_EXPERIMENTS,
    )

    return rest_normalise(
        table,
        feature_columns,
        rest_experiments=rest_experiments,
    )
