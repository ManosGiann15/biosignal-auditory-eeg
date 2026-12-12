"""M3: (b) vs (c) paired test on stub metrics.

First create the stub data:  py -m scripts.generate_stubs
Then run:                     py -m scripts.compare_b_vs_c
"""

from pathlib import Path

from src.stats.paired import load_accuracy, paired_test

ROOT = Path(__file__).resolve().parents[1]
STUB_RESULTS = ROOT / "data" / "stub" / "results"


def main():
    acc_b = load_accuracy(STUB_RESULTS / "b__all__logreg__rest.csv")
    acc_c = load_accuracy(STUB_RESULTS / "c__all__logreg__rest.csv")
    assert list(acc_b.index) == list(acc_c.index), "(b) and (c) have different subjects"

    result = paired_test(acc_b, acc_c)
    print("(b) vs (c), logistic regression, window level, STUB DATA")
    for name, value in result.items():
        print(f"  {name:14s} {value:.4f}")


if __name__ == "__main__":
    main()

    