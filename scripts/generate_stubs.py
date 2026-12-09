
import numpy as np
import pandas as pd

from pathlib import Path
from itertools import combinations


# ==================================================
# 1. Settings
# ==================================================

rng = np.random.default_rng(42)

CHANNELS = ["T7", "F8", "Cz", "P4"]
BANDS = ["delta", "theta", "alpha", "beta", "gamma"]

FS = 200
DURATION = 120

N_SUBJECTS = 20
N_WINDOWS = 5

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "data" / "stub"

PROCESSED = OUT / "processed"
RESULTS = OUT / "results"
PREDICTIONS = RESULTS / "predictions"

PROCESSED.mkdir(parents=True, exist_ok=True)
PREDICTIONS.mkdir(parents=True, exist_ok=True)


# ==================================================
# 2. Generate synthetic EEG signal
# ==================================================

signal = rng.normal(
    loc=0,
    scale=20,
    size=(len(CHANNELS), FS * DURATION)
)

# Save the signal as a NumPy array
np.save(OUT / "signal.npy", signal)

# Save the signal as a Parquet table
signal_df = pd.DataFrame(
    signal.T,
    columns=CHANNELS
)

signal_df.to_parquet(
    OUT / "s01_ex05.parquet",
    index=False
)

# Create example four-second EEG windows
window_size = 4 * FS
hop_size = window_size // 2

windows = np.stack([
    signal[:, start:start + window_size]
    for start in range(
        0,
        signal.shape[1] - window_size + 1,
        hop_size
    )
])

np.save(OUT / "windows.npy", windows)


# ==================================================
# 3. Generate feature names
# ==================================================

feature_names = []

for channel in CHANNELS:

    # Absolute and relative band power
    for band in BANDS:
        feature_names.append(
            f"abspower__{channel}__{band}"
        )

        feature_names.append(
            f"relpower__{channel}__{band}"
        )

    # Band power ratios
    for ratio in [
        "theta_beta",
        "theta_alpha",
        "alpha_beta"
    ]:
        feature_names.append(
            f"ratio__{channel}__{ratio}"
        )

    # Spectral entropy
    feature_names.append(
        f"entropy__{channel}__spectral"
    )

    # Hjorth parameters
    for detail in [
        "activity",
        "mobility",
        "complexity"
    ]:
        feature_names.append(
            f"hjorth__{channel}__{detail}"
        )

    # Statistical features
    for detail in [
        "std",
        "skew",
        "kurtosis"
    ]:
        feature_names.append(
            f"stats__{channel}__{detail}"
        )

# Functional connectivity features
for family in ["coh", "plv", "wpli"]:

    for first, second in combinations(CHANNELS, 2):

        for band in BANDS:
            feature_names.append(
                f"{family}__{first}-{second}__{band}"
            )


# ==================================================
# 4. Generate metadata
# ==================================================

conditions = {
    1: "rest_open",
    2: "rest_closed",
    5: "native",
    6: "non_native",
    7: "neutral",
    8: "native",
    9: "non_native",
    10: "neutral"
}

rows = []

for subject in range(1, N_SUBJECTS + 1):

    for experiment, condition in conditions.items():

        if experiment in [1, 2]:
            sessions = [1, 2, 3]
        else:
            sessions = [0]

        for session in sessions:

            for window in range(N_WINDOWS):

                rows.append({
                    "subject": subject,
                    "experiment": experiment,
                    "condition": condition,
                    "session": session,
                    "window": window
                })

metadata = pd.DataFrame(rows)


# ==================================================
# 5. Generate synthetic feature table
# ==================================================

feature_values = rng.random(
    (len(metadata), len(feature_names))
)

features = pd.DataFrame(
    feature_values,
    columns=feature_names
)

feature_table = pd.concat(
    [metadata, features],
    axis=1
)

feature_table.to_parquet(
    PROCESSED / "features_w4_o50_emdoff.parquet",
    index=False
)


# ==================================================
# 6. Generate predictions and metrics
# ==================================================

for problem in ["a", "b", "c"]:

    if problem == "a":

        data = metadata[
            metadata["experiment"].between(5, 10)
        ].copy()

        y_true = (
            data["experiment"] >= 8
        ).astype(int)

        n_classes = 2

    elif problem == "b":

        data = metadata[
            metadata["experiment"].between(5, 7)
        ].copy()

        y_true = data["experiment"] - 5

        n_classes = 3

    else:

        data = metadata[
            metadata["experiment"].between(8, 10)
        ].copy()

        y_true = data["experiment"] - 8

        n_classes = 3

    predictions = data[
        ["subject", "experiment", "session", "window"]
    ].copy()

    predictions["y_true"] = y_true

    # Generate random class probabilities
    scores = rng.dirichlet(
        np.ones(n_classes),
        size=len(predictions)
    )

    predictions["y_pred"] = scores.argmax(axis=1)

    for i in range(n_classes):
        predictions[f"score_{i}"] = scores[:, i]

    run_name = f"{problem}__all__logreg__rest"

    predictions.to_csv(
        PREDICTIONS / f"{run_name}.csv",
        index=False
    )

    # Artificial per-subject metrics
    metric_rows = []

    for level in ["window", "recording"]:

        for subject in range(1, N_SUBJECTS + 1):

            metric_rows.append({
                "level": level,
                "subject": subject,
                "accuracy": rng.random(),
                "sensitivity": rng.random(),
                "specificity": rng.random(),
                "f1": rng.random()
            })

    metrics = pd.DataFrame(metric_rows)

    metrics.to_csv(
        RESULTS / f"{run_name}.csv",
        index=False
    )


# ==================================================
# 7. Basic validation
# ==================================================

assert signal.shape == (4, 24000)
assert windows.shape == (59, 4, 800)

assert len(feature_names) == 170
assert len(set(feature_names)) == 170

assert feature_table.shape == (1200, 175)
assert not feature_table.isna().any().any()


# ==================================================
# 8. Display results
# ==================================================

(OUT / "SYNTHETIC_ONLY.txt").write_text(
    "Artificial development data. "
    "Do not use for scientific results.\n",
    encoding="utf-8"
)

print("Synthetic data generated successfully!")
print("Signal shape:", signal.shape)
print("Windows shape:", windows.shape)
print("Feature table shape:", feature_table.shape)
print("Number of subjects:", N_SUBJECTS)
print("Output directory:", OUT)
print("WARNING: All generated data are synthetic.")
