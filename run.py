
"""D8: Run the main auditory EEG analysis from data to results."""

import argparse
from copy import deepcopy
from pathlib import Path
from time import perf_counter

from src.evaluate.experiment import run_experiment
from src.data.download import download_dataset
from src.features.build import build_features
from src.features.spectral import load_config


ROOT = Path(__file__).resolve().parent


def run_all(table, config, problems, models, features="all"):
    """Run fixed classifier baselines without grid search.

    Each classifier is evaluated once per requested problem
    using the configured rest-normalisation setting.
    """

    baseline = config.get("baseline", {})

    missing = [
        model for model in models
        if not isinstance(baseline.get(model), dict)
        or not baseline[model]
    ]

    if missing:
        raise ValueError(
            f"Missing fixed baseline settings for: {missing}"
        )

    norm = (
        "rest"
        if config["features"]["rest_normalise"]
        else "none"
    )

    completed = []
    total = len(models) * len(problems)

    print("Evaluation: fixed classifier baselines")
    print("Hyperparameter grid search: disabled")
    print("Rest normalisation:", norm)
    print("Planned experiments:", total)

    for model in models:
        for problem in problems:

            name = (
                f"{problem}__{features}__"
                f"{model}__{norm}__baseline"
            )

            number = len(completed) + 1

            print(
                f"\n[{number}/{total}] Starting {name}",
                flush=True,
            )

            start = perf_counter()

            run_experiment(
                table,
                problem,
                features,
                model,
                config,
                tag="baseline",
                fixed_params=baseline[model],
            )

            elapsed = perf_counter() - start

            print(
                f"[{number}/{total}] Completed {name} "
                f"in {elapsed:.2f} s",
                flush=True,
            )

            completed.append(name)

    return completed


def run_pipeline(config, skip_download=False):
    """Prepare data, extract features and run the main experiments."""

    settings = deepcopy(config)

    for name in ("raw", "parquet", "processed", "results"):
        settings["paths"][name] = str(
            ROOT / settings["paths"][name]
        )

    paths = settings["paths"]
    problems = settings["run"]["problems"]
    features = settings["run"]["features"]
    models = list(settings["models"])

    if not problems or not set(problems).issubset({"a", "b", "c"}):
        raise ValueError("Select problems from a, b and c.")

    if not models:
        raise ValueError("No classifiers configured.")

    if features not in ("all", "bandpower"):
        raise ValueError("Unknown feature set.")

    summary_path = Path(paths["results"]) / "summary.csv"

    if summary_path.exists():
        raise FileExistsError(
            f"Existing results found: {summary_path}. "
            "Choose a new results directory to avoid mixing experiments."
        )

    start = perf_counter()

    print("=" * 60)
    print("D8 — AUDITORY EEG ANALYSIS PIPELINE")
    print("=" * 60)

    print("\n[1/3] Dataset preparation")

    if skip_download:
        print("Using existing local dataset.")
    else:
        download_dataset(
            raw_dir=paths["raw"],
            parquet_dir=paths["parquet"],
        )

    print("\n[2/3] Preprocessing and feature extraction")
    table = build_features(settings)

    print("\n[3/3] Fixed baseline classification and evaluation")
    completed = run_all(
        table,
        settings,
        problems,
        models,
        features=features,
    )

    print("\n" + "=" * 60)
    print("D8 PIPELINE COMPLETED")
    print("=" * 60)
    print("Feature table shape:", table.shape)
    print("Experiments completed:", len(completed))
    print("Results directory:", paths["results"])
    print("Total runtime:", round(perf_counter() - start, 2), "s")

    return completed


def main():
    parser = argparse.ArgumentParser(
        description="Run the auditory EEG fixed-baseline pipeline."
    )

    parser.add_argument(
        "--config",
        type=Path,
        default=ROOT / "configs" / "default.yaml",
    )

    parser.add_argument(
        "--results",
        type=Path,
        help="Use a separate results directory.",
    )

    parser.add_argument(
        "--skip-download",
        action="store_true",
        help="Use an already prepared local dataset.",
    )

    args = parser.parse_args()
    config = load_config(args.config)

    # Keep baseline results separate from E5 and E7.
    if args.results is not None:
        destination = args.results
    else:
        destination = Path(config["paths"]["results"]) / "baseline"

    config["paths"]["results"] = str(destination)

    run_pipeline(config, skip_download=args.skip_download)


if __name__ == "__main__":
    main()
