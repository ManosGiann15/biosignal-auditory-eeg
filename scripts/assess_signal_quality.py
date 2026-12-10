
"""D5: Dataset-wide EEG signal quality assessment."""

from pathlib import Path

import numpy as np
import pandas as pd
import yaml

from src.data.loader import CHANNELS, list_recordings, load_signal
from src.preprocess.pipeline import preprocess


ROOT = Path(__file__).resolve().parents[1]
CONFIG_PATH = ROOT / "configs" / "default.yaml"

RAW_FS = 200
EXPECTED_RECORDINGS = 240


def channel_statistics(signal):
    """Calculate descriptive statistics for each EEG channel.

    Parameters
    ----------
    signal : numpy.ndarray
        EEG signal with shape (4, n_samples).

    Returns
    -------
    pandas.DataFrame
        One row per channel in the standard project channel order.

    Notes
    -----
    Standard deviation is calculated with ddof=0.
    Exact flatness does not detect every possible signal artifact.
    """

    signal = np.asarray(signal, dtype=np.float64)

    if signal.ndim != 2 or signal.shape[0] != len(CHANNELS):
        raise ValueError("Expected signal shape (4, n_samples).")

    if signal.shape[1] == 0:
        raise ValueError("Signal contains no samples.")

    if not np.isfinite(signal).all():
        raise ValueError("Signal contains NaN or infinite values.")

    return pd.DataFrame(
        {
            "channel": CHANNELS,
            "mean": np.mean(signal, axis=1),
            "std": np.std(signal, axis=1, ddof=0),
            "minimum": np.min(signal, axis=1),
            "maximum": np.max(signal, axis=1),
            "peak_to_peak": np.ptp(signal, axis=1),
            "flat_channel": np.ptp(signal, axis=1) == 0,
        }
    )


def iqr_bounds(values, multiplier=1.5):
    """Return exploratory lower and upper IQR outlier bounds."""

    values = np.asarray(values, dtype=np.float64)

    if values.ndim != 1 or values.size == 0:
        raise ValueError("Expected a non-empty one-dimensional array.")

    if not np.isfinite(values).all():
        raise ValueError("Values must be finite.")

    if not np.isfinite(multiplier) or multiplier < 0:
        raise ValueError("IQR multiplier must be finite and non-negative.")

    q1, q3 = np.percentile(values, [25, 75])

    iqr = q3 - q1

    lower = q1 - multiplier * iqr
    upper = q3 + multiplier * iqr

    return float(lower), float(upper)


def flag_sd_outliers(table):
    """Flag unusual SD values separately by channel.

    Raw and preprocessed signals are assessed independently.
    These flags are diagnostic indicators, not exclusion rules.
    """

    table = table.copy()

    for stage in ("raw", "cleaned"):

        sd_column = f"{stage}_std"

        table[f"{stage}_sd_lower_bound"] = np.nan
        table[f"{stage}_sd_upper_bound"] = np.nan

        table[f"{stage}_low_sd"] = False
        table[f"{stage}_high_sd"] = False

        for channel in CHANNELS:

            mask = table["channel"] == channel

            if not mask.any():
                continue

            values = table.loc[mask, sd_column]

            lower, upper = iqr_bounds(values)

            table.loc[mask, f"{stage}_sd_lower_bound"] = lower
            table.loc[mask, f"{stage}_sd_upper_bound"] = upper

            table.loc[mask, f"{stage}_low_sd"] = (
                values < lower
            )

            table.loc[mask, f"{stage}_high_sd"] = (
                values > upper
            )

    return table


def assess_recording(record, config):
    """Calculate raw and preprocessed channel statistics."""

    path = Path(record.path)

    raw = load_signal(path)

    raw_stats = channel_statistics(raw)

    cleaned, fs = preprocess(raw, RAW_FS, config)

    cleaned_stats = channel_statistics(cleaned)

    raw_stats = raw_stats.rename(
        columns={
            column: f"raw_{column}"
            for column in raw_stats.columns
            if column != "channel"
        }
    )

    cleaned_stats = cleaned_stats.rename(
        columns={
            column: f"cleaned_{column}"
            for column in cleaned_stats.columns
            if column != "channel"
        }
    )

    table = raw_stats.merge(
        cleaned_stats,
        on="channel",
        validate="one_to_one",
    )

    metadata = {
        "recording": path.stem,
        "subject": int(record.subject),
        "experiment": int(record.experiment),
        "session": int(record.session),
        "raw_samples": raw.shape[1],
        "cleaned_samples": cleaned.shape[1],
        "raw_fs": RAW_FS,
        "cleaned_fs": fs,
        "raw_duration_s": raw.shape[1] / RAW_FS,
        "cleaned_duration_s": cleaned.shape[1] / fs,
    }

    for column, value in reversed(list(metadata.items())):
        table.insert(0, column, value)

    return table


def assess_dataset(config):
    """Assess all segmented EEG recordings."""

    raw_dir = ROOT / config["paths"]["raw"]

    parquet_dir = (
        raw_dir.parent / "parquet" / "Segmented_Data"
    )

    if parquet_dir.is_dir():
        dataset_dir = parquet_dir
    else:
        dataset_dir = raw_dir / "Segmented_Data"

    recordings = list_recordings(dataset_dir)

    if len(recordings) != EXPECTED_RECORDINGS:
        raise ValueError(
            f"Expected {EXPECTED_RECORDINGS} recordings, "
            f"found {len(recordings)}."
        )

    print("D5 — Dataset-wide signal quality assessment")
    print(f"Dataset: {dataset_dir}")
    print(f"Recordings: {len(recordings)}")
    print()

    tables = []

    for index, record in enumerate(
        recordings.itertuples(index=False),
        start=1,
    ):

        try:
            tables.append(assess_recording(record, config))

        except Exception as error:
            raise RuntimeError(
                f"Quality assessment failed for {record.path}"
            ) from error

        if index % 20 == 0 or index == len(recordings):
            print(f"Assessed {index}/{len(recordings)} recordings")

    table = pd.concat(tables, ignore_index=True)

    expected_rows = EXPECTED_RECORDINGS * len(CHANNELS)

    if len(table) != expected_rows:
        raise RuntimeError(
            f"Expected {expected_rows} channel rows, "
            f"found {len(table)}."
        )

    if table.duplicated(
        subset=["recording", "channel"]
    ).any():
        raise RuntimeError("Duplicate recording-channel rows.")

    table = flag_sd_outliers(table)

    return table


def save_results(table, output_dir):
    """Save detailed, recording-level and flagged quality tables."""

    output_dir.mkdir(parents=True, exist_ok=True)

    detailed_path = (
        output_dir / "signal_quality_channels.csv"
    )

    table.to_csv(detailed_path, index=False)

    metadata = [
        "recording",
        "subject",
        "experiment",
        "session",
        "raw_samples",
        "raw_duration_s",
        "cleaned_samples",
        "cleaned_duration_s",
    ]

    recording_table = (
        table[metadata]
        .drop_duplicates()
        .set_index("recording")
    )

    for stage in ("raw", "cleaned"):

        spread = table.pivot(
            index="recording",
            columns="channel",
            values=f"{stage}_std",
        )

        spread = spread.reindex(columns=CHANNELS)

        spread.columns = [
            f"{channel}_{stage}_std"
            for channel in spread.columns
        ]

        recording_table = recording_table.join(spread)

    recording_path = (
        output_dir / "signal_quality_recordings.csv"
    )

    recording_table.reset_index().to_csv(
        recording_path,
        index=False,
    )

    flag_columns = [
        "raw_flat_channel",
        "cleaned_flat_channel",
        "raw_low_sd",
        "raw_high_sd",
        "cleaned_low_sd",
        "cleaned_high_sd",
    ]

    flagged = table.loc[
        table[flag_columns].any(axis=1)
    ].copy()

    flagged_path = (
        output_dir / "signal_quality_outliers.csv"
    )

    flagged.to_csv(flagged_path, index=False)

    print()
    print("Quality tables saved:")
    print(detailed_path)
    print(recording_path)
    print(flagged_path)

    return flagged


def print_summary(table, flagged):
    """Print dataset-level diagnostic results."""

    print()
    print("=" * 60)
    print("D5 QUALITY ASSESSMENT SUMMARY")
    print("=" * 60)

    print(
        f"Recordings: "
        f"{table['recording'].nunique()}"
    )

    print(f"Recording-channel combinations: {len(table)}")

    print(
        f"Raw flat channels: "
        f"{table['raw_flat_channel'].sum()}"
    )

    print(
        f"Cleaned flat channels: "
        f"{table['cleaned_flat_channel'].sum()}"
    )

    print(
        f"Raw low-SD flags: "
        f"{table['raw_low_sd'].sum()}"
    )

    print(
        f"Raw high-SD flags: "
        f"{table['raw_high_sd'].sum()}"
    )

    print(
        f"Cleaned low-SD flags: "
        f"{table['cleaned_low_sd'].sum()}"
    )

    print(
        f"Cleaned high-SD flags: "
        f"{table['cleaned_high_sd'].sum()}"
    )

    print(f"Unique flagged channel rows: {len(flagged)}")

    print(
        f"Recordings containing flags: "
        f"{flagged['recording'].nunique()}"
    )

    print()
    print("Raw SD summary by channel:")

    print(
        table.groupby("channel")["raw_std"]
        .describe()
        .reindex(CHANNELS)
        .round(4)
        .to_string()
    )

    print()
    print("Cleaned SD summary by channel:")

    print(
        table.groupby("channel")["cleaned_std"]
        .describe()
        .reindex(CHANNELS)
        .round(4)
        .to_string()
    )

    print()
    print("Ten highest cleaned SD values:")

    print(
        table.nlargest(10, "cleaned_std")[
            ["recording", "channel", "raw_std", "cleaned_std"]
        ]
        .round(4)
        .to_string(index=False)
    )

    print()
    print("Ten lowest cleaned SD values:")

    print(
        table.nsmallest(10, "cleaned_std")[
            ["recording", "channel", "raw_std", "cleaned_std"]
        ]
        .round(4)
        .to_string(index=False)
    )

    print()
    print("No recordings have been excluded.")


def main():

    with CONFIG_PATH.open() as file:
        config = yaml.safe_load(file)

    output_dir = (
        ROOT / config["paths"]["results"] / "diagnostics"
    )

    table = assess_dataset(config)

    flagged = save_results(table, output_dir)

    print_summary(table, flagged)

    print()
    print("D5 signal quality assessment completed successfully.")


if __name__ == "__main__":
    main()
