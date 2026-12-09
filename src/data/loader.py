
"""Discover and load EEG recordings in canonical channel order."""

from pathlib import Path
import re

import numpy as np
import pandas as pd


# ==================================================
# 1. Settings
# ==================================================

CHANNELS = ["T7", "F8", "Cz", "P4"]

RECORDING_PATTERN = re.compile(
    r"s(\d{2})_ex(\d{2})(?:_s(\d{2}))?"
)


# ==================================================
# 2. Parse recording filenames
# ==================================================

def parse_filename(path):
    """Extract subject, experiment and session."""

    filename = Path(path).stem

    match = RECORDING_PATTERN.fullmatch(filename)

    if match is None:
        raise ValueError(
            f"Invalid recording filename: {filename}"
        )

    subject = int(match.group(1))
    experiment = int(match.group(2))

    session_text = match.group(3)

    if session_text is None:
        session = 0
    else:
        session = int(session_text)

    # Validate subject identifier.
    if not 1 <= subject <= 20:
        raise ValueError(
            f"Invalid subject: {subject}"
        )

    # Validate experiment and session.
    if experiment in [1, 2]:

        if session not in [1, 2, 3]:
            raise ValueError(
                f"Invalid resting session: {filename}"
            )

    elif experiment in range(5, 11):

        if session_text is not None:
            raise ValueError(
                f"Unexpected auditory session: {filename}"
            )

    else:

        raise ValueError(
            f"Invalid experiment: {experiment}"
        )

    return subject, experiment, session


# ==================================================
# 3. Discover available EEG recordings
# ==================================================

def list_recordings(raw_dir):
    """Return recording metadata as a Pandas DataFrame."""

    raw_dir = Path(raw_dir)

    if not raw_dir.is_dir():
        raise FileNotFoundError(
            f"Directory not found: {raw_dir}"
        )

    # Accept either a dataset directory or its parent.
    segmented_dir = raw_dir / "Segmented_Data"

    if segmented_dir.is_dir():
        raw_dir = segmented_dir

    # Prefer Parquet when both formats are available.
    files = sorted(raw_dir.glob("*.parquet"))

    if not files:
        files = sorted(raw_dir.glob("*.csv"))

    rows = []

    for path in files:

        subject, experiment, session = (
            parse_filename(path)
        )

        rows.append({
            "subject": subject,
            "experiment": experiment,
            "session": session,
            "path": str(path.resolve())
        })

    if not rows:
        raise FileNotFoundError(
            f"No EEG recordings found in {raw_dir}"
        )

    recordings = pd.DataFrame(
        rows,
        columns=[
            "subject",
            "experiment",
            "session",
            "path"
        ]
    )

    recordings = recordings.sort_values(
        ["subject", "experiment", "session"]
    ).reset_index(drop=True)

    return recordings


# ==================================================
# 4. Load an EEG recording
# ==================================================

def load_signal(path):
    """Return an EEG array with shape (4, n_samples)."""

    path = Path(path)

    if path.suffix.lower() == ".parquet":

        df = pd.read_parquet(path)

    elif path.suffix.lower() == ".csv":

        # df = pd.read_csv(
        #     path,
        #     float_precision="round_trip"
        # )

        df = pd.read_csv(path)

    else:

        raise ValueError(
            f"Unsupported file format: {path.suffix}"
        )

    # Remove accidental whitespace from column names.
    df.columns = [
        str(column).strip()
        for column in df.columns
    ]

    missing_channels = [
        channel
        for channel in CHANNELS
        if channel not in df.columns
    ]

    if missing_channels:

        raise ValueError(
            f"Missing EEG channels: {missing_channels}\n"
            f"Available columns: {df.columns.tolist()}\n"
            f"File: {path}"
        )

    # Select channels by name, not by position.
    signal = df[CHANNELS].to_numpy(
        dtype=np.float64
    ).T

    if signal.shape[0] != 4:
        raise ValueError(
            f"Unexpected signal shape: {signal.shape}"
        )

    if signal.shape[1] == 0:
        raise ValueError(
            f"Empty EEG recording: {path}"
        )

    return signal
