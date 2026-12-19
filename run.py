
"""D8: Run the main auditory EEG analysis from data to results."""

import argparse
from copy import deepcopy
from pathlib import Path
from time import perf_counter

from scripts.run_e5 import run_all
from src.data.download import download_dataset
from src.features.build import build_features
from src.features.spectral import load_config


ROOT = Path(__file__).resolve().parent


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

    print("\n[3/3] Classification and evaluation")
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
        description="Run the auditory EEG analysis pipeline."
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

    if args.results is not None:
        config["paths"]["results"] = str(args.results)

    run_pipeline(config, skip_download=args.skip_download)


if __name__ == "__main__":
    main()
