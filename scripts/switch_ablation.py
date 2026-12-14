"""M6: EMD and rest normalisation on/off, compared pairwise per subject.

For every switch, problem, classifier and level: each subject's accuracy with the switch
off and on, and the paired test of M3 (Wilcoxon, rank-biserial, bootstrap CI) on the
difference (on - off). Exploratory, so no correction for multiple tests
(docs/analysis_plan.md, Section 5.2).

    py -m scripts.switch_ablation results/ablations
"""

import argparse
from pathlib import Path

import pandas as pd
import yaml

from src.stats.paired import load_accuracy, paired_test

# switch -> (ablation with the switch OFF, ablation with the switch ON)
SWITCHES = {
    "emd": ("default", "emdon"),
    "rest_normalisation": ("norest", "default"),
}


def score_file(folder, problem, features, model, ablation):
    """Per-subject score file that the ablation runner (M4) wrote for one run."""
    matches = sorted(Path(folder).glob(f"{problem}__{features}__{model}__*__{ablation}.csv"))
    if len(matches) != 1:
        raise FileNotFoundError(
            f"Expected one score file for {problem}, {model}, {ablation} in {folder}, "
            f"found {len(matches)}")
    return matches[0]



def switch_table(folder, plan, levels=("window", "recording")):
    """One row per switch x problem x model x level, with the paired comparison."""
    rows = []
    for switch, (off, on) in SWITCHES.items():
        for problem in plan["problems"]:
            for model in plan["models"]:
                for level in levels:
                    acc_off = load_accuracy(
                        score_file(folder, problem, plan["features"], model, off), level)
                    acc_on = load_accuracy(
                        score_file(folder, problem, plan["features"], model, on), level)
                    if list(acc_off.index) != list(acc_on.index):
                        raise ValueError(f"Different subjects in {off} and {on}")

                    result = paired_test(acc_off, acc_on)  # difference = on - off
                    rows.append({
                        "switch": switch, "problem": problem, "model": model,
                        "level": level, "n_subjects": result["n_subjects"],
                        "mean_off": result["mean_b"], "mean_on": result["mean_c"],
                        "mean_diff": result["mean_diff"],
                        "ci_low": result["ci_low"], "ci_high": result["ci_high"],
                        "p_value": result["p_value"],
                        "rank_biserial": result["rank_biserial"],
                    })
    return pd.DataFrame(rows)



def main():
    parser = argparse.ArgumentParser(description="M6: EMD and rest normalisation on/off.")
    parser.add_argument("folder", help="folder with the ablation score files (M4)")
    parser.add_argument("--plan", default="configs/ablations.yaml")
    parser.add_argument("--out", help="output CSV, instead of <folder>/switch_ablation.csv")
    args = parser.parse_args()

    plan = yaml.safe_load(Path(args.plan).read_text(encoding="utf-8"))
    table = switch_table(args.folder, plan)

    print(table.round(3).to_string(index=False))
    out = Path(args.out) if args.out else Path(args.folder) / "switch_ablation.csv"
    out.parent.mkdir(parents=True, exist_ok=True)
    table.to_csv(out, index=False)
    print("Saved:", out)


if __name__ == "__main__":
    main()